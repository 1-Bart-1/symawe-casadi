#include "vortex_wing.hpp"

#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "circulation.hpp"
#include "vortices.h"

namespace vsm {
namespace {

constexpr double AERO_CENTRE = 0.25, CONTROL_POINT = 0.75; ///< shares of the chord

const std::vector<std::string> SOLVED = {"solved.induced_vel", "solved.chord_weight",
                                         "solved.induced_gap", "balance"};
/// What the weights of the artificial viscosity follow.
const std::vector<std::string> WEIGHED = {"alpha", "width", "chord"};

std::vector<std::string> given(const LiftTable &lift) {
    if (lift.deflections.empty()) return {"le", "te", "inflow", "circulation"};
    return {"le", "te", "inflow", "deflection", "circulation"};
}

/// The table with level ends, far enough out for any angle.
Tables level_beyond(const LiftTable &lift) {
    constexpr double FULL_TURN = 2 * M_PI;
    const std::vector<double> &grid = lift.alpha_grid;
    Tables level{{grid.at(0) - FULL_TURN}, {}, lift.deflections};
    level.grid.insert(level.grid.end(), grid.begin(), grid.end());
    level.grid.push_back(grid.back() + FULL_TURN);
    long n = grid.size(), n_deflections = std::max<long>(1, lift.deflections.size());
    if (lift.cl.cols() != n * n_deflections)
        throw std::invalid_argument("the lift does not fit its angles and deflections");
    MatrixXd extended(lift.cl.rows(), (n + 2) * n_deflections);
    for (long k = 0; k < n_deflections; k++)
        extended.middleCols(k * (n + 2), n + 2) << lift.cl.col(k * n),
            lift.cl.middleCols(k * n, n), lift.cl.col(k * n + n - 1);
    level.values.push_back(extended);
    return level;
}

/// Which point and which ring each pair of the two stands for, [block of points][ring][lane],
/// the last point repeated to fill its block.
struct Pairs {
    Indices point, ring;

    Pairs(int n_points, int n_rings) {
        for (int block = 0; block < blocks_of(n_points); block++)
            for (int j = 0; j < n_rings; j++)
                for (int lane = 0; lane < LANES; lane++) {
                    point.push_back(std::min(block * LANES + lane, n_points - 1));
                    ring.push_back(j);
                }
    }
    int count() const { return point.size(); }
    /// The pair of `i` and `j` among `n_rings`.
    static int index(int i, int j, int n_rings) {
        return (i / LANES * n_rings + j) * LANES + i % LANES;
    }
};

/// The inputs of a kernel over pairs that describe the ring, its wake leaving along the inflow
/// of its own panel.
std::map<std::string, Source> of_rings(const Pairs &pairs) {
    Indices next = pairs.ring;
    for (int &section : next) section++;
    return {{"bound_1", {"bound_1", pairs.ring}},   {"bound_2", {"bound_2", pairs.ring}},
            {"te_1", {"te", pairs.ring}},           {"te_2", {"te", next}},
            {"wake_dir", {"wake_dir", pairs.ring}}, {"speed", {"wake_speed", pairs.ring}}};
}

/// Add `field`, the velocity at `n_points` points `points` that the wing's rings induce, and
/// `field`.per_ring, the velocity there from unit circulation on each ring.
void add_induced(Network &net, const std::string &field, const compiled_kernel &kernel,
                 const std::string &points, int n_points, int n_rings,
                 const std::map<std::string, Constant> &constants) {
    Pairs pairs(n_points, n_rings);
    std::string per_ring = field + ".per_ring";
    net.add_field(field, 3, n_points);
    net.add_field(per_ring, 3, pairs.count());
    auto inputs = of_rings(pairs);
    inputs.insert({"point", {points, pairs.point}});
    net.apply(kernel, pairs.count(), inputs, constants, {{"velocity", {per_ring.c_str()}}});
}

/// Sum `field`.per_ring times the circulation of each ring into `field`.
void sum_rings(Network &net, const std::string &field, int n_points, int n_rings) {
    Pairs pairs(n_points, n_rings);
    std::vector<double> once(pairs.count(), 0.0);
    for (int i = 0; i < n_points; i++)
        for (int j = 0; j < n_rings; j++) once[Pairs::index(i, j, n_rings)] = 1;
    net.apply(kernel_ring_share, pairs.count(),
              {{"velocity", {field + ".per_ring", range(pairs.count())}},
               {"circulation", {"circulation", pairs.ring}}},
              {}, {{"induced", {{field, pairs.point, once}}}});
}

/// Add what the rings induce at the aerodynamic centres, where a panel sees the trailed vortices
/// and what the bound ones' being curved, swept or cut by oblique ribs adds, less what they
/// induce at the control points, to `solved.induced_gap`.
void add_centre_gap(Network &net, int n, double core_fraction) {
    add_induced(net, "centre", kernel_trailed_velocity, "aero_centre", n, n, {});
    Pairs pairs(n, n);
    Indices all = range(pairs.count()), next_point = pairs.point, next_ring = pairs.ring;
    for (Indices *sections : {&next_point, &next_ring})
        for (int &section : *sections) section++;
    net.add_field("arc", 1, n + 1);
    Combination lengths;
    for (int section = 1; section <= n; section++)
        for (int panel = 0; panel < section; panel++) lengths.push_back({panel, section, 1.0});
    net.combine("arc", "width", lengths);
    net.add_field("core_fraction", 1, 1, MatrixXd::Constant(1, 1, core_fraction));
    const char *corners[] = {"unrolled.bound_1", "unrolled.bound_2", "unrolled.te_1",
                             "unrolled.te_2"};
    for (const char *corner : corners) net.add_field(corner, 3, pairs.count());
    net.apply(kernel_unrolled_ring, pairs.count(),
              {{"point", {"aero_centre", pairs.point}}, {"x", {"x", pairs.point}},
               {"y", {"y", pairs.point}}, {"arc_own_1", {"arc", pairs.point}},
               {"arc_own_2", {"arc", next_point}}, {"arc_1", {"arc", pairs.ring}},
               {"arc_2", {"arc", next_ring}}, {"chord", {"chord", pairs.ring}}},
              {{"centre_at", AERO_CENTRE}},
              {{"bound_1", {corners[0]}}, {"bound_2", {corners[1]}}, {"te_1", {corners[2]}},
               {"te_2", {corners[3]}}});
    for (const ChordStrip &strip : chord_strips()) {
        auto add_spread = [&](const Source &bound_1, const Source &bound_2, const Source &te_1,
                              const Source &te_2, double sign) {
            net.apply(kernel_spread_ring, pairs.count(),
                      {{"point", {"aero_centre", pairs.point}}, {"bound_1", bound_1},
                       {"bound_2", bound_2}, {"te_1", te_1}, {"te_2", te_2},
                       {"speed", {"wake_speed", pairs.point}},
                       {"core_fraction", {"core_fraction", Indices(pairs.count(), 0)}}},
                      {{"centre_at", AERO_CENTRE}, {"chordwise", strip.chordwise}},
                      {{"velocity", {{"centre.per_ring", all, sign * strip.share}}}});
        };
        add_spread({"bound_1", pairs.ring}, {"bound_2", pairs.ring}, {"te", pairs.ring},
                   {"te", next_ring}, 1);
        add_spread(corners[0], corners[1], corners[2], corners[3], -1);
    }
    sum_rings(net, "centre", n, n);
    net.copy("solved.induced_gap", range(n), "centre");
    net.copy("solved.induced_gap", range(n), "induced", -1);
}

/// The panels' geometry and flow in the wake of their circulation, up to its balance.
Network wire(int n, const LiftTable &lift, const VortexSettings &settings) {
    Network net;
    Indices left = range(n), right = range(n, 1), before = range(n, -1), after = range(n, 1);
    before.front() = 0, after.back() = n - 1;
    std::vector<double> is_first(n, 0.0), is_last(n, 0.0);
    is_first.front() = is_last.back() = 1;

    for (const char *edge : {"le", "te"}) net.add_field(edge, 3, n + 1, {}, Order::COLUMNS);
    net.add_field("inflow", 3, n, {}, Order::COLUMNS);
    bool deflects = !lift.deflections.empty();
    if (deflects) net.add_field("deflection", 1, n, {}, Order::COLUMNS);
    if (lift.is_sampled()) net.add_field("lift_line", 2, n, {}, Order::COLUMNS);
    net.add_field("circulation", 1, n, {}, Order::COLUMNS);
    for (const char *vector : {"x", "y", "z", "aero_centre", "control_point", "bound_1",
                               "bound_2", "wake_dir", "flow"})
        net.add_field(vector, 3, n);
    for (const char *scalar : {"width", "chord_weight", "chord", "wake_speed", "far.chordwise",
                               "far.normal", "chordwise", "normal", "alpha", "speed", "balance",
                               "solved.chord_weight"})
        net.add_field(scalar, 1, n);
    if (!lift.is_sampled()) net.add_field("lift_line", 2, n);
    net.add_field("solved.induced_vel", 3, n);
    net.add_field("solved.induced_gap", 3, n);

    std::map<std::string, Source> edges = {{"le_1", {"le", left}}, {"te_1", {"te", left}},
                                           {"le_2", {"le", right}}, {"te_2", {"te", right}}};
    net.apply(kernel_panel_width, n, edges, {{"centre_at", AERO_CENTRE}},
              {{"width", {"width"}}});
    net.apply(kernel_chord_weight, n,
              {{"width_before", {"width", before}}, {"width", "width"},
               {"width_after", {"width", after}}},
              {{"is_first", is_first}, {"is_last", is_last}},
              {{"chord_weight", {"chord_weight"}}});
    edges.insert({"chord_weight", "chord_weight"});
    net.apply(kernel_vortex_panel, n, edges,
              {{"centre_at", AERO_CENTRE},
               {"control_at", settings.lifting_line ? AERO_CENTRE : CONTROL_POINT}},
              {{"x", {"x"}}, {"y", {"y"}}, {"z", {"z"}}, {"chord", {"chord"}},
               {"aero_centre", {"aero_centre"}}, {"control_point", {"control_point"}},
               {"bound_1", {"bound_1"}}, {"bound_2", {"bound_2"}}});
    net.apply(kernel_wake, n, {{"inflow", "inflow"}}, {},
              {{"wake_dir", {"wake_dir"}}, {"speed", {"wake_speed"}}});

    if (settings.lifting_line) {
        add_induced(net, "induced", kernel_trailed_velocity, "control_point", n, n, {});
    } else {
        add_induced(net, "induced", kernel_ring_velocity, "control_point", n, n,
                    {{"core_fraction", settings.core_fraction}});
        // a control point does not see its own 2-D section's vortex
        Indices own;
        for (int i = 0; i < n; i++) own.push_back(Pairs::index(i, i, n));
        net.apply(kernel_self_induction, n,
                  {{"point", "control_point"}, {"bound_1", "bound_1"}, {"bound_2", "bound_2"}},
                  {}, {{"velocity", {{"induced.per_ring", own, -1.0}}}});
    }

    // the parts of the flow that the fixed-point iteration sums
    Pairs pairs(n, n);
    net.add_field("per_ring.chordwise", 1, pairs.count());
    net.add_field("per_ring.normal", 1, pairs.count());
    net.apply(kernel_section_components, pairs.count(),
              {{"velocity", "induced.per_ring"}, {"x", {"x", pairs.point}},
               {"z", {"z", pairs.point}}},
              {}, {{"chordwise", {"per_ring.chordwise"}}, {"normal", {"per_ring.normal"}}});
    net.apply(kernel_section_components, n, {{"velocity", "inflow"}, {"x", "x"}, {"z", "z"}}, {},
              {{"chordwise", {"far.chordwise"}}, {"normal", {"far.normal"}}});

    sum_rings(net, "induced", n, n);
    net.copy("flow", range(n), "inflow");
    net.copy("flow", range(n), "induced");
    net.apply(kernel_section_components, n, {{"velocity", "flow"}, {"x", "x"}, {"z", "z"}}, {},
              {{"chordwise", {"chordwise"}}, {"normal", {"normal"}}});
    net.apply(kernel_section_flow, n, {{"chordwise", "chordwise"}, {"normal", "normal"}}, {},
              {{"alpha", {"alpha"}}, {"speed", {"speed"}}});
    if (deflects) {
        net.add_field("lift_cell", 4, n);
        net.look_up("lift_cell", {"alpha", "deflection"}, level_beyond(lift));
        net.apply(kernel_deflected_lift, n,
                  {{"lift_cell", "lift_cell"}, {"deflection", "deflection"}}, {},
                  {{"lift_line", {"lift_line"}}});
    } else if (!lift.is_sampled()) {
        net.look_up("lift_line", {"alpha"}, level_beyond(lift));
    }
    net.apply(kernel_section_circulation, n,
              {{"speed", "speed"}, {"chord", "chord"}, {"alpha", "alpha"},
               {"lift_line", "lift_line"}},
              {}, {{"circulation", {"balance"}}});
    net.copy("balance", range(n), "circulation", -1);
    net.copy("solved.induced_vel", range(n), "induced");
    net.copy("solved.chord_weight", range(n), "chord_weight");
    net.eliminate_first = {"induced.per_ring"};
    if (settings.correct_aoa && !settings.lifting_line) {
        add_centre_gap(net, n, settings.core_fraction);
        net.eliminate_first.push_back("centre.per_ring");
    }
    return net;
}

Indices all_but(const Indices &stages, const Indices &without) {
    Indices rest;
    std::ranges::set_difference(stages, without, std::back_inserter(rest));
    return rest;
}

const std::vector<std::string> LOOP_READS = {"per_ring.chordwise", "per_ring.normal",
                                             "far.chordwise", "far.normal", "chord"};

/// The second difference along the span of the artificial viscosity, as a matrix.
MatrixXd span_difference(int n) {
    MatrixXd difference = MatrixXd::Zero(n, n);
    for (int i = 0; i < n; i++) {
        double factors[3];
        Smoothing::stencil(n, i, factors);
        for (int k = std::max(i - 1, 0); k <= std::min(i + 1, n - 1); k++)
            difference(i, k) = factors[k - i + 1];
    }
    return difference;
}

/// An elliptic circulation of 1 m^2/s at most at the `points` of the panels, (3, panels), over
/// the span from the first section to the last.
VectorXd elliptic(const Matrix3Xd &le, const Matrix3Xd &points) {
    Eigen::Vector3d first = le.col(0), last = le.col(le.cols() - 1), span = last - first;
    VectorXd place = (points.colwise() - 0.5 * (first + last)).transpose() * span
                     / span.squaredNorm();
    return (1 - (2 * place.array()).square()).max(0).sqrt().matrix();
}

} // namespace

VortexPlan::VortexPlan(LiftTable table, VortexSettings settings)
    : lift(std::move(table)), settings(settings), network(wire(n_panels(), lift, settings)),
      compiled(network, network.field("circulation").offset + n_panels()),
      geometry(stages_leading_to(network, LOOP_READS)),
      response(all_but(stages_leading_to(network, SOLVED), geometry)),
      derivative(network, given(lift), SOLVED) {
    if (settings.viscosity > 0)
        for (const std::string &field : WEIGHED)
            of_weights.push_back(
                std::make_unique<const Derivative>(network, given(lift), std::vector{field}));
    if (settings.viscosity > 0 && !lift.deflections.empty())
        throw std::invalid_argument(
            "the artificial viscosity is not for a wing whose lift is over deflections");
    if (settings.loop < VSM_RELAXED || settings.loop > VSM_NEWTON)
        throw std::invalid_argument("there is no such loop of the circulation");
}

VortexWing::VortexWing(std::shared_ptr<const VortexPlan> plan)
    : plan(std::move(plan)), circulation(VectorXd::Zero(this->plan->n_panels())),
      values(this->plan->compiled.values()) {}

MatrixXd VortexWing::read(const std::string &field) const {
    return plan->network.field(field).read(values.data());
}

MatrixXd VortexWing::lift_at(const VectorXd &deflection) const {
    const LiftTable &lift = plan->lift;
    int n = lift.alpha_grid.size();
    MatrixXd at(lift.cl.rows(), n);
    const std::vector<double> &grid = lift.deflections;
    for (int i = 0; i < at.rows(); i++) {
        int above = std::ranges::upper_bound(grid, deflection[i]) - grid.begin();
        int cell = std::clamp(above - 1, 0, int(grid.size()) - 2);
        double share = (deflection[i] - grid[cell]) / (grid[cell + 1] - grid[cell]);
        at.row(i) = (1 - share) * lift.cl.row(i).segment(cell * n, n)
                    + share * lift.cl.row(i).segment((cell + 1) * n, n);
    }
    return at;
}

void VortexWing::solve(const WingFlow &flow, const LiftSampler &sample) {
    const Network &net = plan->network;
    const VortexSettings &settings = plan->settings;
    int n = plan->n_panels();
    bool deflects = !plan->lift.deflections.empty();
    if (flow.le.cols() != n + 1 || flow.te.cols() != n + 1 || flow.inflow.cols() != n
        || flow.deflection.size() != (deflects ? n : 0))
        throw std::invalid_argument("the flow does not fit the wing's panels");
    net.field("le").write(flow.le, values.data());
    net.field("te").write(flow.te, values.data());
    net.field("inflow").write(flow.inflow, values.data());
    if (deflects) net.field("deflection").write(flow.deflection.transpose(), values.data());
    plan->compiled.reset(values.data());
    plan->compiled.run(plan->geometry, values.data());

    auto at = [&](const char *field) { return values.data() + net.field(field).offset; };
    WingInFlow wing{n, at("per_ring.chordwise"), at("per_ring.normal"), at("far.chordwise"),
                    at("far.normal"), at("chord"), at("width"), {}, settings.viscosity};
    PanelFlow panels(n);
    if (settings.elliptic_start && circulation.isZero(0))
        circulation = elliptic(flow.le, read("control_point"));
    Numbers gamma(circulation.begin(), circulation.end());
    gamma.resize(panels.target.size());
    MatrixXd deflected;
    SampledLift sampled;
    if (plan->lift.is_sampled()) {
        const double none = 0;
        wing.polars.assign(n, {1, 1, &none, {&none}});
        evaluate(wing, gamma.data(), panels);
        sampled = sample(Eigen::Map<VectorXd>(panels.alpha.data(), n));
        wing.polars.clear();
        int n_samples = sampled.alpha.rows();
        for (int i = 0; i < n; i++)
            wing.polars.push_back({n_samples, 1, &sampled.alpha(0, i), {&sampled.cl(0, i)}});
    } else {
        const std::vector<double> &grid = plan->lift.alpha_grid;
        if (deflects) deflected = lift_at(flow.deflection);
        const MatrixXd &lift = deflects ? deflected : plan->lift.cl;
        for (int i = 0; i < n; i++)
            wing.polars.push_back({int(grid.size()), n, grid.data(), {&lift(i, 0)}});
    }
    CirculationSettings loop;
    vsm_default_circulation_settings(&loop);
    loop.loop = settings.loop;
    loop.max_iterations = settings.max_iterations;
    loop.tolerance = settings.rtol;
    loop.smallest_circulation = 1e-3;
    loop.unrelaxed = 1;
    loop.relaxation = settings.relaxation;
    loop.damped = 0;
    CirculationReport report = vsm::solve(wing, loop, gamma.data(), panels);
    if (!report.converged)
        throw std::runtime_error(report.iterations == settings.max_iterations
                                     ? "the circulation did not converge in "
                                           + std::to_string(report.iterations) + " iterations"
                                     : "the circulation is not finite in this flow");
    circulation = Eigen::Map<VectorXd>(gamma.data(), n);
    net.field("circulation").write(circulation.transpose(), values.data());
    if (plan->lift.is_sampled()) {
        evaluate(wing, gamma.data(), panels);
        MatrixXd lines(2, n);
        for (int i = 0; i < n; i++) {
            Line line = wing.polars[i].line(LIFT, panels.alpha[i]);
            lines.col(i) << line.at, line.slope;
        }
        net.field("lift_line").write(lines, values.data());
    }
    plan->compiled.run(plan->response, values.data());

    weight.resize(0);
    Smoothing smoothing(wing);
    VectorXd alpha = angle_of_attack();
    if (!(settings.viscosity > 0) || !smoothing.weigh(alpha.data())) return;
    auto as_vector = [n](const std::vector<double> &numbers, int first = 0) -> VectorXd {
        return Eigen::Map<const VectorXd>(numbers.data() + first, n);
    };
    std::vector<double> by_size = smoothing.weight_slopes_to_size(alpha.data());
    weight = as_vector(smoothing.weight);
    weight_by_alpha = as_vector(smoothing.weight_slopes(alpha.data()));
    weight_by_width = as_vector(by_size);
    weight_by_area = as_vector(by_size, n);
}

MatrixXd VortexWing::sensitivity() {
    if (pool.empty()) pool = plan->derivative.pool();
    plan->derivative.evaluate(plan->compiled, values.data(), pool.data());
    MatrixXd all = plan->derivative.matrix(pool.data());
    int n = plan->n_panels();
    long n_solved = 7 * n, n_given = all.cols() - n;
    MatrixXd balance = all.middleRows(n_solved, n);
    if (weight.size()) {
        // past stall, what stays in balance is the lift's circulation less
        // (1 - weight difference) circulation
        auto slopes_of = [&](int field) -> MatrixXd {
            const Derivative &slopes = *plan->of_weights[field];
            Numbers own = slopes.pool();
            slopes.evaluate(plan->compiled, values.data(), own.data());
            return slopes.matrix(own.data());
        };
        MatrixXd by_alpha = slopes_of(0), by_width = slopes_of(1), by_chord = slopes_of(2);
        MatrixXd difference = span_difference(n);
        MatrixXd area = read("chord") * by_width + read("width") * by_chord;
        MatrixXd weight_change = weight_by_alpha.asDiagonal() * by_alpha
                                 + weight_by_width.asDiagonal() * by_width
                                 + weight_by_area * area;
        balance += (difference * circulation).asDiagonal() * weight_change;
        balance.rightCols(n) += weight.asDiagonal() * difference;
    }
    // the circulation keeps its balance: its derivative follows by the implicit function theorem
    MatrixXd circulation_response =
        -balance.rightCols(n).partialPivLu().solve(balance.leftCols(n_given));
    return all.topLeftCorner(n_solved, n_given)
           + all.block(0, n_given, n_solved, n) * circulation_response;
}

} // namespace vsm
