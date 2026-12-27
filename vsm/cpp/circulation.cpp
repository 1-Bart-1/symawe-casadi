#include "circulation.hpp"

#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <deque>
#include <stdexcept>

#include "network.hpp"
#include "vortices.h"

namespace vsm {
namespace {

double lift_slope(const Polar &polar, double alpha) {
    constexpr double REACH = Smoothing::REACH;
    return (polar.value(LIFT, alpha + REACH) - polar.value(LIFT, alpha - REACH)) / (2 * REACH);
}

/// `sum` += the `per_ring` numbers of a block of panels, [ring][lane], times each ring's
/// `circulation`.
void add_rings(int n, const double *__restrict per_ring, const double *__restrict circulation,
               double *__restrict sum) {
    constexpr int APART = 8; // summed apart, to keep the processor's multipliers busy
    for (int lane = 0; lane < LANES; lane += 4, per_ring += 4) {
        quad sums[APART] = {};
        int ring = 0;
        for (; ring + APART <= n; ring += APART)
            for (int k = 0; k < APART; k++)
                sums[k] += circulation[ring + k] * load(per_ring + (ring + k) * LANES);
        for (; ring < n; ring++) sums[0] += circulation[ring] * load(per_ring + ring * LANES);
        for (int k = 1; k < APART; k++) sums[0] += sums[k];
        store(sum + lane, load(sum + lane) + sums[0]);
    }
}

/// What takes a smoothed circulation back to the unsmoothed one.
MatrixXd smoother(int n, const Smoothing *smoothing) {
    MatrixXd matrix = MatrixXd::Identity(n, n);
    for (int i = 0; smoothing && i < n; i++) {
        double factors[3];
        Smoothing::stencil(n, i, factors);
        for (int side = -1; side <= 1; side++)
            if (i + side >= 0 && i + side < n)
                matrix(i, i + side) -= smoothing->weight[i] * factors[side + 1];
    }
    return matrix;
}

/// A solve under way.
class Solver {
public:
    Solver(const WingInFlow &wing, const CirculationSettings &settings, PanelFlow &flow)
        : wing(wing), settings(settings), flow(flow), n(wing.n), smoothing(wing) {}

    CirculationReport relaxed(double *circulation);
    CirculationReport anderson(double *circulation);
    CirculationReport newton(double *circulation);

private:
    using Vector = Eigen::VectorXd;

    /// `flow.target` for `circulation`, smoothed.
    void evaluate_target(const double *circulation) {
        evaluate(wing, circulation, flow);
        report.evaluations++;
        smoothed = wing.viscosity > 0 && smoothing.weigh(flow.alpha.data());
        if (smoothed) smoothing.apply(flow.target.data());
    }
    double relative(double change, double largest) const {
        double reference = std::max(largest, settings.smallest_circulation);
        return change / (reference > 0 ? reference : 1e-4);
    }
    /// Take note of `change`; whether to stop.
    bool settled(double change) {
        report.change = change;
        report.converged = change < settings.tolerance;
        if (report.converged) return true;
        changes.push_back(change);
        size_t patience = settings.patience;
        if (!patience || changes.size() <= patience) return false;
        double recent = *std::min_element(changes.end() - patience, changes.end());
        before = std::min(before, changes[changes.size() - patience - 1]);
        report.stagnated = recent > before * (1 - settings.improvement);
        return report.stagnated;
    }

    /// Where Newton's method is: the circulation, what is left of its balance and the
    /// derivative of that.
    struct Point {
        Vector circulation, residual;
        MatrixXd jacobian, smoother;
        PanelFlow flow;
        bool smoothed;
        double size() const { return residual.norm(); }
        bool finite() const { return residual.allFinite(); }
    };
    Point point_at(const Vector &circulation);
    double change_at(const Point &point) const {
        return relative(point.residual.lpNorm<Eigen::Infinity>(),
                        point.circulation.lpNorm<Eigen::Infinity>());
    }

    const WingInFlow &wing;
    const CirculationSettings &settings;
    PanelFlow &flow;
    const int n;
    Smoothing smoothing;
    bool smoothed = false;
    std::vector<double> changes;
    double before = INFINITY; ///< the least change before the last `patience` ones
    CirculationReport report{};
};

CirculationReport Solver::relaxed(double *circulation) {
    double w = settings.relaxation;
    Numbers next(flow.target.size());
    for (int iteration = 0; iteration < settings.max_iterations; iteration++) {
        evaluate_target(circulation);
        report.iterations++;
        double change = 0, largest = 0, total = 0; ///< not finite where any number is not
        #pragma omp simd reduction(max : change, largest) reduction(+ : total)
        for (int i = 0; i < n; i++) {
            next[i] = (1 - w) * circulation[i] + w * flow.target[i];
            double moved = std::fabs(next[i] - circulation[i]), size = std::fabs(next[i]);
            change = moved > change ? moved : change;
            largest = size > largest ? size : largest;
            total += next[i];
        }
        if (!std::isfinite(total)) break;
        std::swap_ranges(next.begin(), next.begin() + n, circulation);
        if (settled(relative(settings.unrelaxed ? change / w : change, largest))) break;
        size_t k = changes.size();
        if (settings.damped && wing.viscosity <= 0 && iteration >= 5
            && changes[k - 1] > changes[k - 2] && changes[k - 2] < changes[k - 3])
            for (int i = 0; i < n; i++) circulation[i] = 0.75 * circulation[i] + 0.25 * next[i];
    }
    return report;
}

/// Anderson's acceleration of the relaxed step (Walker and Ni 2011).
CirculationReport Solver::anderson(double *circulation) {
    constexpr double DAMPING = 1e-10; ///< of the least squares, over the mean of its diagonal
    size_t depth = std::max(1, settings.anderson_depth);
    Vector x = Eigen::Map<Vector>(circulation, n), step(n);
    Numbers wide(flow.target.size());
    auto take = [&] {
        std::copy_n(x.data(), n, wide.data());
        evaluate_target(wide.data());
        step = settings.relaxation * (Eigen::Map<Vector>(flow.target.data(), n) - x);
        return step.allFinite();
    };
    std::deque<Vector> points, steps;
    take();
    for (int iteration = 0; iteration < settings.max_iterations; iteration++) {
        report.iterations = iteration + 1;
        double change = step.lpNorm<Eigen::Infinity>();
        if (settings.unrelaxed) change /= settings.relaxation;
        if (settled(relative(change, (x + step).lpNorm<Eigen::Infinity>()))) break;
        points.push_back(x), steps.push_back(step);
        if (steps.size() > depth + 1) points.pop_front(), steps.pop_front();
        double mixing = settings.anderson_mixing;
        x += mixing * step;
        if (int m = steps.size() - 1; m > 0) {
            MatrixXd by_step(n, m), by_point(n, m);
            for (int j = 0; j < m; j++) {
                by_step.col(j) = steps[j + 1] - steps[j];
                by_point.col(j) = points[j + 1] - points[j];
            }
            MatrixXd square = by_step.transpose() * by_step;
            square.diagonal().array() += DAMPING * square.trace() / m;
            x -= (by_point + mixing * by_step)
                 * square.partialPivLu().solve(by_step.transpose() * step);
        }
        if (!take()) {
            x = points.back();
            take();
            break;
        }
    }
    Eigen::Map<Vector>(circulation, n) = x;
    return report;
}

Solver::Point Solver::point_at(const Vector &circulation) {
    Numbers wide(flow.target.size());
    std::copy_n(circulation.data(), n, wide.data());
    evaluate(wing, wide.data(), flow);
    report.evaluations++;
    bool stalled = wing.viscosity > 0 && smoothing.weigh(flow.alpha.data());
    const Smoothing *smooth = stalled ? &smoothing : nullptr;
    Point point{circulation, Vector(n), {}, smoother(n, smooth), flow, stalled};
    point.jacobian = balance_jacobian(wing, circulation.data(), flow, smooth, true);
    point.residual = point.smoother * circulation - Eigen::Map<Vector>(flow.target.data(), n);
    return point;
}

/// Newton's method with a line search and, where that stalls at a corner of the polars,
/// implicit steps in a pseudo time that grow back to Newton's (Kelley and Keyes 1998).
CirculationReport Solver::newton(double *circulation) {
    constexpr double LEAST_STEP = 1.0 / 256, DECREASE = 1e-4, LARGEST_GROWTH = 10;
    double first_time_step = settings.pseudo_time_step, time_step = INFINITY;
    Point here = point_at(Eigen::Map<Vector>(circulation, n));
    while (here.finite()) {
        report.change = change_at(here);
        report.converged = report.change < settings.tolerance;
        if (report.converged || report.iterations >= settings.max_iterations) break;
        MatrixXd system = here.jacobian;
        if (std::isfinite(time_step)) system += here.smoother / time_step;
        Vector move = -system.partialPivLu().solve(here.residual);
        bool moved = false;
        if (!std::isfinite(time_step)) {
            double merit = 0.5 * here.residual.squaredNorm();
            double slope = move.dot(here.jacobian.transpose() * here.residual);
            for (double step = 1; !moved && slope < 0 && step >= LEAST_STEP; step /= 2) {
                Point there = point_at(here.circulation + step * move);
                moved = there.finite()
                        && 0.5 * there.residual.squaredNorm() <= merit + DECREASE * step * slope;
                if (moved) here = std::move(there);
            }
            if (!moved) time_step = first_time_step;
        } else {
            if (move.allFinite()) {
                Point there = point_at(here.circulation + move);
                double shrinks = there.finite() ? here.size() / there.size() : 0;
                // the smoothing sets in with a jump, across which the sizes do not compare
                bool jumped = there.finite() && there.smoothed != here.smoothed;
                moved = shrinks >= 0.5 || (jumped && time_step <= first_time_step);
                if (moved) {
                    here = std::move(there);
                    double grown = time_step * std::min(shrinks, LARGEST_GROWTH);
                    time_step = jumped ? first_time_step : std::max(first_time_step, grown);
                    if (time_step > 1e6 * first_time_step) time_step = INFINITY;
                }
            }
            if (!moved && (time_step /= 4) < 1e-4 * first_time_step) break;
        }
        report.iterations += moved;
    }
    Eigen::Map<Vector>(circulation, n) = here.circulation;
    flow = std::move(here.flow);
    return report;
}

} // namespace

PanelFlow::PanelFlow(int n) {
    size_t lanes = size_t(blocks_of(n)) * LANES;
    for (Numbers *numbers : {&chordwise, &normal, &alpha, &speed, &target, &lift_at, &lift_slope})
        numbers->resize(lanes);
    from.assign(lanes, INFINITY), to.assign(lanes, -INFINITY);
    tables.assign(lanes, nullptr), cells.assign(lanes, 0);
}

namespace {

/// Hold the lines of the lift at the angles `alpha` of the block of lanes from `first`.
void find_lines(const WingInFlow &wing, const double *alpha, int first, PanelFlow &flow) {
    for (int lane = 0; lane < LANES; lane++) {
        int at = first + lane;
        const Polar &polar = wing.polars[std::min(at, wing.n - 1)];
        int last = polar.n - 1;
        int cell = polar.alpha ? polar.cell(alpha[lane], flow.cells[at]) : 0;
        Line lift = polar.alpha ? polar.line(LIFT, alpha[lane], cell)
                                : polar.line(LIFT, alpha[lane]);
        flow.lift_at[at] = lift.at, flow.lift_slope[at] = lift.slope;
        if (!polar.alpha) continue;
        flow.cells[at] = cell, flow.tables[at] = polar.values[LIFT];
        flow.from[at] = cell < 0 ? -INFINITY : polar.alpha[cell];
        flow.to[at] = cell < 0      ? std::nextafter(polar.alpha[0], INFINITY)
                      : cell < last ? polar.alpha[cell + 1]
                                    : INFINITY;
    }
}

} // namespace

void evaluate(const WingInFlow &wing, const double *circulation, PanelFlow &flow) {
    int n = wing.n;
    for (int first = 0; first < n; first += LANES) {
        alignas(64) double components[2 * LANES], flowing[2 * LANES], in[5 * LANES];
        std::copy_n(wing.far_x + first, LANES, components);
        std::copy_n(wing.far_z + first, LANES, components + LANES);
        add_rings(n, wing.ring_x + long(first) * n, circulation, components);
        add_rings(n, wing.ring_z + long(first) * n, circulation, components + LANES);
        kernel_section_flow.values(components, nullptr, flowing);
        const double *alpha = flowing, *speed = flowing + LANES;
        std::copy_n(components, LANES, &flow.chordwise[first]);
        std::copy_n(components + LANES, LANES, &flow.normal[first]);
        std::copy_n(alpha, LANES, &flow.alpha[first]);
        std::copy_n(speed, LANES, &flow.speed[first]);
        std::copy_n(speed, LANES, in);
        std::copy_n(wing.chord + first, LANES, in + LANES);
        std::copy_n(alpha, LANES, in + 2 * LANES);
        int held = 0;
        for (int lane = 0; lane < LANES; lane++) {
            int at = first + lane;
            held += int(alpha[lane] >= flow.from[at]) & int(alpha[lane] < flow.to[at])
                    & int(flow.tables[at] == wing.polars[std::min(at, n - 1)].values[LIFT]);
        }
        if (held < LANES) find_lines(wing, alpha, first, flow);
        std::copy_n(&flow.lift_at[first], LANES, in + 3 * LANES);
        std::copy_n(&flow.lift_slope[first], LANES, in + 4 * LANES);
        kernel_section_circulation.values(in, nullptr, &flow.target[first]);
    }
}

MatrixXd balance_jacobian(const WingInFlow &wing, const double *circulation,
                          const PanelFlow &flow, const Smoothing *smoothing, bool rounded) {
    int n = wing.n;
    MatrixXd jacobian = smoother(n, smoothing);
    std::vector<double> weight_slopes;
    if (smoothing) weight_slopes = smoothing->weight_slopes(flow.alpha.data());
    for (int i = 0; i < n; i++) {
        double alpha = flow.alpha[i], speed = flow.speed[i];
        double slope = rounded ? lift_slope(wing.polars[i], alpha)
                               : wing.polars[i].line(LIFT, alpha).slope;
        double by_alpha = 0.5 * speed * wing.chord[i] * slope;
        if (smoothing) by_alpha += weight_slopes[i] * smoothing->difference(circulation, i);
        double by_speed = flow.target[i] / speed;
        double sine = flow.normal[i] / speed, cosine = flow.chordwise[i] / speed;
        double by_x = by_speed * cosine - by_alpha * sine / speed;
        double by_z = by_speed * sine + by_alpha * cosine / speed;
        size_t row = size_t(i / LANES) * n * LANES + i % LANES;
        for (int ring = 0; ring < n; ring++)
            jacobian(i, ring) -= by_x * wing.ring_x[row + size_t(ring) * LANES]
                                 + by_z * wing.ring_z[row + size_t(ring) * LANES];
    }
    return jacobian;
}

bool below_onset(int n, const double *induced, const double *inflow) {
    using Vectors = Eigen::Map<const Eigen::Matrix3Xd>;
    return (Vectors(induced, 3, n).colwise().norm().array()
            < Vectors(inflow, 3, n).colwise().norm().array())
        .all();
}

CirculationReport solve(const WingInFlow &wing, CirculationSettings settings,
                        double *circulation, PanelFlow &flow,
                        const std::function<bool(const double *)> &is_physical) {
    constexpr double STABLE_SHARE = 0.8; ///< of the largest relaxation that converges
    const CirculationSettings asked = settings;
    if (!(asked.relaxation >= 0 && asked.anderson_relaxation >= 0))
        throw std::invalid_argument("a relaxation may not be below 0");
    if (asked.loop < VSM_RELAXED || asked.loop > VSM_NEWTON)
        throw std::invalid_argument("there is no such loop");
    const Numbers start(circulation, circulation + flow.target.size());
    auto stable = [&] { return STABLE_SHARE * relaxation_limit(wing, asked.at_aero_centre); };
    auto run = [&](int loop, double relaxation) {
        const int most[] = {asked.max_iterations, asked.anderson_iterations,
                            asked.newton_iterations};
        settings.loop = loop;
        settings.max_iterations = most[loop];
        settings.relaxation = relaxation;
        std::ranges::copy(start, circulation);
        Solver solver(wing, settings, flow);
        CirculationReport report = loop == VSM_RELAXED    ? solver.relaxed(circulation)
                                   : loop == VSM_ANDERSON ? solver.anderson(circulation)
                                                          : solver.newton(circulation);
        report.loop = loop;
        report.relaxation = relaxation;
        double largest = asked.smallest_circulation;
        for (int i = 0; i < wing.n; i++) largest = std::max(largest, std::fabs(circulation[i]));
        double within = asked.atol + asked.tolerance * largest;
        bool is_root = report.converged || (loop == VSM_NEWTON && report.change * largest < within);
        report.physical = !is_root || !asked.physical_only || is_physical(circulation);
        report.converged = is_root && report.physical;
        return report;
    };
    auto relaxed = [&] { return asked.relaxation > 0 ? asked.relaxation : stable(); };
    if (asked.loop == VSM_NEWTON || asked.loop == VSM_ANDERSON) {
        double own = asked.anderson_relaxation;
        CirculationReport report =
            run(asked.loop, asked.loop == VSM_NEWTON || own > 0 ? own : relaxed());
        if (report.converged || !asked.falls_back) return report;
    }
    double relaxation = relaxed();
    CirculationReport report = run(VSM_RELAXED, relaxation);
    if (!report.converged && relaxation > asked.retried_above) {
        report = run(VSM_RELAXED, std::min(relaxation / 2, stable()));
        report.retried = 1;
    }
    return report;
}

Smoothing::Smoothing(const WingInFlow &wing)
    : weight(wing.n, 0.0), wing(wing), area(0), stall(wing.n, INFINITY),
      negative_stall(wing.n, -INFINITY) {
    if (wing.viscosity <= 0) return;
    for (int i = 0; i < wing.n; i++) {
        area += wing.width[i] * wing.chord[i];
        auto samples = wing.polars[i].lift_samples();
        auto lift = [&](int k) { return samples[k].second; };
        auto turns = [&](int k, int sign) {
            return sign * lift(k) > 0 && sign * lift(k) > sign * lift(k - 1)
                   && sign * lift(k) > sign * lift(k + 1);
        };
        int n_samples = samples.size();
        for (int k = 1; k < n_samples - 1 && std::isinf(stall[i]); k++)
            if (turns(k, 1)) stall[i] = samples[k].first;
        for (int k = n_samples - 2; k > 0 && std::isinf(negative_stall[i]); k--)
            if (turns(k, -1)) negative_stall[i] = samples[k].first;
    }
}

void Smoothing::gather(const double *alpha, int first, double *inputs) const {
    for (int lane = 0; lane < LANES; lane++) {
        int panel = std::min(first + lane, wing.n - 1);
        const Polar &polar = wing.polars[panel];
        const double given[] = {wing.viscosity, area, wing.width[panel],
                                polar.value(LIFT, alpha[panel] + REACH),
                                polar.value(LIFT, alpha[panel] - REACH)};
        for (int k = 0; k < 5; k++) inputs[k * LANES + lane] = given[k];
    }
}

bool Smoothing::weigh(const double *alpha) {
    int n = wing.n;
    bool stalled = false;
    for (int i = 0; i < n; i++) stalled |= alpha[i] > stall[i] || alpha[i] < negative_stall[i];
    if (!stalled || n < 3) return false;
    double inputs[5 * LANES], reach[LANES], found[LANES];
    std::fill_n(reach, LANES, REACH);
    for (int first = 0; first < n; first += LANES) {
        gather(alpha, first, inputs);
        kernel_smoothing_weight.values(inputs, reach, found);
        std::copy_n(found, std::min(LANES, n - first), &weight[first]);
    }
    return std::ranges::any_of(weight, [](double each) { return each > 0; });
}

std::vector<double> Smoothing::weight_slopes_to(const double *alpha,
                                                std::array<int, 2> inputs) const {
    int n = wing.n;
    std::vector<double> slopes(2 * n);
    double given[5 * LANES], reach[LANES], jacobian[5 * LANES];
    std::fill_n(reach, LANES, REACH);
    for (int first = 0; first < n; first += LANES) {
        gather(alpha, first, given);
        kernel_smoothing_weight.jacobian(given, reach, jacobian);
        for (int i = first; i < std::min(first + LANES, n); i++)
            for (int k = 0; k < 2; k++)
                slopes[k * n + i] = jacobian[inputs[k] * LANES + i - first];
    }
    return slopes;
}

std::vector<double> Smoothing::weight_slopes_to_size(const double *alpha) const {
    return weight_slopes_to(alpha, {2, 1});
}

std::vector<double> Smoothing::weight_slopes_to_lift(const double *alpha) const {
    return weight_slopes_to(alpha, {3, 4});
}

std::vector<double> Smoothing::weight_slopes(const double *alpha) const {
    int n = wing.n;
    std::vector<double> by_lift = weight_slopes_to_lift(alpha), slopes(n);
    for (int i = 0; i < n; i++)
        slopes[i] = by_lift[i] * wing.polars[i].line(LIFT, alpha[i] + REACH).slope
                    + by_lift[n + i] * wing.polars[i].line(LIFT, alpha[i] - REACH).slope;
    return slopes;
}

void Smoothing::stencil(int n, int i, double factors[3]) {
    bool tip = i == 0 || i == n - 1;
    factors[0] = factors[2] = tip ? 4.0 / 3 : 1;
    factors[1] = tip ? -4 : -2;
}

double Smoothing::difference(const double *values, int i) const {
    double factors[3];
    stencil(wing.n, i, factors);
    return factors[1] * values[i] + (i > 0 ? factors[0] * values[i - 1] : 0)
           + (i < wing.n - 1 ? factors[2] * values[i + 1] : 0);
}

void Smoothing::apply(double *target) const {
    int n = wing.n;
    std::vector<double> above(n); // of the eliminated system
    double before = 0;
    for (int i = 0; i < n; i++) {
        double factors[3];
        stencil(n, i, factors);
        double below = i > 0 ? -weight[i] * factors[0] : 0;
        double pivot = 1 - weight[i] * factors[1] - below * (i > 0 ? above[i - 1] : 0);
        above[i] = -weight[i] * factors[2] / pivot;
        before = target[i] = (target[i] - below * before) / pivot;
    }
    for (int i = n - 2; i >= 0; i--) target[i] -= above[i] * target[i + 1];
}

double relaxation_limit(const WingInFlow &wing, bool at_aero_centre) {
    double steepest = 0;
    for (int i = 0; i < wing.n; i++) {
        const Polar &polar = wing.polars[i];
        auto samples = polar.lift_samples();
        double slope = samples.empty() ? lift_slope(polar, 0) : 0;
        for (auto [alpha, lift] : samples) slope = std::max(slope, lift_slope(polar, alpha));
        if (wing.width[i] > 0)
            steepest = std::max(steepest, wing.chord[i] / wing.width[i] * slope);
    }
    double limit = 2 / (1 + 0.25 * steepest);
    return std::clamp(at_aero_centre ? limit : limit / 2, 1e-3, 1.0);
}

} // namespace vsm
