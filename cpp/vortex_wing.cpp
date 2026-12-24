#include "vortex_wing.hpp"

#include <Eigen/Geometry>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "vortices.h"

namespace symawe {
namespace {

const std::vector<std::string> GIVEN = {"le", "te", "inflow", "circulation"};
const std::vector<std::string> SOLVED = {"solved.induced_vel", "solved.chord_weight",
                                         "balance"};

/// The tables with level ends, far enough out for any angle.
Tables level_beyond(const std::vector<double> &grid, const std::vector<const MatrixXd *> &tables) {
    constexpr double FULL_TURN = 2 * M_PI;
    Tables level{{grid.at(0) - FULL_TURN}, {}};
    level.grid.insert(level.grid.end(), grid.begin(), grid.end());
    level.grid.push_back(grid.back() + FULL_TURN);
    for (const MatrixXd *table : tables) {
        if (table->rows() != tables[0]->rows() || table->cols() != long(grid.size()))
            throw std::invalid_argument("the polars do not fit their angles and panels");
        MatrixXd extended(table->rows(), table->cols() + 2);
        extended << table->col(0), *table, table->rightCols(1);
        level.values.push_back(extended);
    }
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

/// The panels' geometry and flow in the wake of their circulation, up to its balance.
Network wire(int n, const Tables &lift, const VortexSettings &settings) {
    Network net;
    Indices left = range(n), right = range(n, 1), before = range(n, -1), after = range(n, 1);
    before.front() = 0, after.back() = n - 1;
    std::vector<double> is_first(n, 0.0), is_last(n, 0.0);
    is_first.front() = is_last.back() = 1;

    for (const char *edge : {"le", "te"}) net.add_field(edge, 3, n + 1, {}, Order::COLUMNS);
    net.add_field("inflow", 3, n, {}, Order::COLUMNS);
    net.add_field("circulation", 1, n, {}, Order::COLUMNS);
    for (const char *vector : {"x", "y", "z", "aero_centre", "control_point", "bound_1",
                               "bound_2", "wake_dir", "flow"})
        net.add_field(vector, 3, n);
    for (const char *scalar : {"width", "chord_weight", "chord", "wake_speed", "far.chordwise",
                               "far.normal", "chordwise", "normal", "alpha", "speed", "balance",
                               "solved.chord_weight"})
        net.add_field(scalar, 1, n);
    net.add_field("lift_line", 2, n);
    net.add_field("solved.induced_vel", 3, n);

    std::map<std::string, Source> edges = {{"le_1", {"le", left}}, {"te_1", {"te", left}},
                                           {"le_2", {"le", right}}, {"te_2", {"te", right}}};
    net.apply(kernel_panel_width, n, edges, {}, {{"width", {"width"}}});
    net.apply(kernel_chord_weight, n,
              {{"width_before", {"width", before}}, {"width", "width"},
               {"width_after", {"width", after}}},
              {{"is_first", is_first}, {"is_last", is_last}},
              {{"chord_weight", {"chord_weight"}}});
    edges.insert({"chord_weight", "chord_weight"});
    net.apply(kernel_vortex_panel, n, edges, {},
              {{"x", {"x"}}, {"y", {"y"}}, {"z", {"z"}}, {"chord", {"chord"}},
               {"aero_centre", {"aero_centre"}}, {"control_point", {"control_point"}},
               {"bound_1", {"bound_1"}}, {"bound_2", {"bound_2"}}});
    net.apply(kernel_wake, n, {{"inflow", "inflow"}}, {},
              {{"wake_dir", {"wake_dir"}}, {"speed", {"wake_speed"}}});

    add_induced(net, "induced", kernel_ring_velocity, "control_point", n, n,
                {{"core_fraction", settings.core_fraction}});
    // a control point does not see its own 2-D section's vortex
    Indices own;
    for (int i = 0; i < n; i++) own.push_back(Pairs::index(i, i, n));
    net.apply(kernel_self_induction, n,
              {{"point", "control_point"}, {"bound_1", "bound_1"}, {"bound_2", "bound_2"}}, {},
              {{"velocity", {{"induced.per_ring", own, -1.0}}}});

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
    net.look_up("lift_line", "alpha", lift);
    net.apply(kernel_circulation_balance, n,
              {{"circulation", "circulation"}, {"speed", "speed"}, {"chord", "chord"},
               {"alpha", "alpha"}, {"lift_line", "lift_line"}},
              {}, {{"balance", {"balance"}}});
    net.copy("solved.induced_vel", range(n), "induced");
    net.copy("solved.chord_weight", range(n), "chord_weight");
    net.eliminate_first = {"induced.per_ring"};
    return net;
}

Indices all_but(const Indices &stages, const Indices &without) {
    Indices rest;
    std::ranges::set_difference(stages, without, std::back_inserter(rest));
    return rest;
}

const std::vector<std::string> LOOP_READS = {"per_ring.chordwise", "per_ring.normal",
                                             "far.chordwise", "far.normal", "chord"};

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

} // namespace

VortexPlan::VortexPlan(Polars given, VortexSettings settings)
    : polars(std::move(given)), settings(settings),
      network(wire(n_panels(), level_beyond(polars.alpha_grid, {&polars.cl}), settings)),
      compiled(network, network.field("circulation").offset + n_panels()),
      geometry(stages_leading_to(network, LOOP_READS)),
      response(all_but(stages_leading_to(network, SOLVED), geometry)),
      lift(level_beyond(polars.alpha_grid, {&polars.cl})), derivative(network, GIVEN, SOLVED) {}

VortexWing::VortexWing(std::shared_ptr<const VortexPlan> plan)
    : plan(std::move(plan)), circulation(VectorXd::Zero(this->plan->n_panels())),
      values(this->plan->compiled.values()) {}

MatrixXd VortexWing::read(const std::string &field) const {
    return plan->network.field(field).read(values.data());
}

void VortexWing::solve(const WingFlow &flow) {
    const Network &net = plan->network;
    const VortexSettings &settings = plan->settings;
    int n = plan->n_panels();
    if (flow.le.cols() != n + 1 || flow.te.cols() != n + 1 || flow.inflow.cols() != n)
        throw std::invalid_argument("the flow does not fit the wing's panels");
    net.field("le").write(flow.le, values.data());
    net.field("te").write(flow.te, values.data());
    net.field("inflow").write(flow.inflow, values.data());
    plan->compiled.reset(values.data());
    plan->compiled.run(plan->geometry, values.data());

    auto at = [&](const char *field) { return values.data() + net.field(field).offset; };
    const double *ring_x = at("per_ring.chordwise"), *ring_z = at("per_ring.normal");
    const double *far_x = at("far.chordwise"), *far_z = at("far.normal"), *chord = at("chord");
    Numbers gamma(circulation.begin(), circulation.end()), balance(plan->n_wide());
    gamma.resize(plan->n_wide());
    double worst = INFINITY, largest = 0;
    for (int iteration = 0; !(worst < settings.rtol * std::max(largest, 1e-3)); iteration++) {
        if (iteration == settings.max_iterations)
            throw std::runtime_error("the circulation did not converge in "
                                     + std::to_string(iteration) + " iterations");
        for (int first = 0; first < n; first += LANES) {
            alignas(64) double components[2 * LANES], flowing[2 * LANES], in[6 * LANES];
            std::copy_n(far_x + first, LANES, components);
            std::copy_n(far_z + first, LANES, components + LANES);
            add_rings(n, ring_x + long(first) * n, gamma.data(), components);
            add_rings(n, ring_z + long(first) * n, gamma.data(), components + LANES);
            kernel_section_flow.values(components, nullptr, flowing);
            const double *alpha = flowing, *speed = flowing + LANES;
            std::copy_n(gamma.data() + first, LANES, in);
            std::copy_n(speed, LANES, in + LANES);
            std::copy_n(chord + first, LANES, in + 2 * LANES);
            std::copy_n(alpha, LANES, in + 3 * LANES);
            for (int lane = 0; lane < LANES; lane++) {
                const double *line =
                    plan->lift.lines_at(std::min(first + lane, n - 1), alpha[lane]);
                in[4 * LANES + lane] = line[0];
                in[5 * LANES + lane] = line[1];
            }
            kernel_circulation_balance.values(in, nullptr, balance.data() + first);
        }
        double total = 0; ///< not finite where any balance is not
        worst = largest = 0;
        #pragma omp simd reduction(max : worst, largest) reduction(+ : total)
        for (int i = 0; i < n; i++) {
            gamma[i] += settings.relaxation * balance[i];
            double change = std::fabs(balance[i]), size = std::fabs(gamma[i]);
            worst = change > worst ? change : worst;
            largest = size > largest ? size : largest;
            total += balance[i];
        }
        if (!std::isfinite(total))
            throw std::runtime_error("the circulation is not finite in this flow");
        n_iterations++;
    }
    circulation = Eigen::Map<VectorXd>(gamma.data(), n);
    net.field("circulation").write(circulation.transpose(), values.data());
    plan->compiled.run(plan->response, values.data());
}

MatrixXd VortexWing::sensitivity() {
    if (pool.empty()) pool = plan->derivative.pool();
    plan->derivative.evaluate(plan->compiled, values.data(), pool.data());
    MatrixXd all = plan->derivative.matrix(pool.data());
    int n = plan->n_panels();
    long n_solved = all.rows() - n, n_given = all.cols() - n;
    // the circulation keeps its balance: its derivative follows by the implicit function theorem
    MatrixXd circulation_response =
        -all.bottomRightCorner(n, n).partialPivLu().solve(all.bottomLeftCorner(n, n_given));
    return all.topLeftCorner(n_solved, n_given)
           + all.topRightCorner(n_solved, n) * circulation_response;
}

namespace {

/// Shares of the bound vorticity over the chord of a thin airfoil, and where each lies.
struct ThinAirfoil {
    static constexpr int STRIPS = 24;
    std::vector<double> chordwise, weight;

    ThinAirfoil() {
        double total = 0;
        for (int k = 0; k < STRIPS; k++) {
            double phi = (k + 0.5) * (M_PI / 2) / STRIPS;
            chordwise.push_back(std::pow(std::sin(phi), 2));
            weight.push_back(std::pow(std::cos(phi), 2));
            total += weight.back();
        }
        for (double &share : weight) share /= total;
    }
};

/// Add to the wing's network the forces on its panels and on the legs between them.
///
/// The drag of a panel acts along the flow at its quarter chord, which sees the trailed
/// system, corrected for what a curved or swept bound vortex adds to it.
Network wire_loads(const VortexPlan &plan, double rho) {
    Network net = plan.network;
    int n = plan.n_panels();
    const Polars &polars = plan.polars;
    for (const char *vector : {"quarter_flow", "force", "moment"}) net.add_field(vector, 3, n);
    for (const char *vector : {"leg", "leg_point", "leg_flow", "leg_force"})
        net.add_field(vector, 3, n + 1);
    net.add_field("arc", 1, n + 1);
    net.add_field("net_circulation", 1, n + 1);
    net.add_field("polar_lines", 6, n);

    Combination cumulative;
    for (int i = 0; i < n; i++)
        for (int section = i + 1; section <= n; section++) cumulative.push_back({i, section, 1});
    net.combine("arc", "width", cumulative);
    add_induced(net, "quarter", kernel_trailed_velocity, "aero_centre", n, n, {});
    ThinAirfoil airfoil;
    Indices point, ring, pair;
    std::vector<double> chordwise, weight;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            for (int strip = 0; strip < ThinAirfoil::STRIPS; strip++) {
                point.push_back(i), ring.push_back(j), pair.push_back(Pairs::index(i, j, n));
                chordwise.push_back(airfoil.chordwise[strip]);
                weight.push_back(airfoil.weight[strip]);
            }
    auto next = [](Indices sections) {
        for (int &section : sections) section++;
        return sections;
    };
    net.apply(kernel_unrolled_difference, point.size(),
              {{"point", {"aero_centre", point}}, {"x", {"x", point}}, {"y", {"y", point}},
               {"arc_own_1", {"arc", point}}, {"arc_own_2", {"arc", next(point)}},
               {"arc_1", {"arc", ring}}, {"arc_2", {"arc", next(ring)}},
               {"chord", {"chord", ring}}, {"bound_1", {"bound_1", ring}},
               {"bound_2", {"bound_2", ring}}, {"te_1", {"te", ring}},
               {"te_2", {"te", next(ring)}}, {"speed", {"wake_speed", point}}},
              {{"core_fraction", plan.settings.core_fraction}, {"chordwise", chordwise},
               {"weight", weight}},
              {{"velocity", {{"quarter.per_ring", pair}}}});
    sum_rings(net, "quarter", n, n);
    net.copy("quarter_flow", range(n), "inflow");
    net.copy("quarter_flow", range(n), "quarter");
    net.look_up("polar_lines", "alpha",
                level_beyond(polars.alpha_grid, {&polars.cl, &polars.cd, &polars.cm}));
    net.apply(kernel_section_forces, n,
              {{"flow", "quarter_flow"}, {"speed", "speed"}, {"alpha", "alpha"},
               {"polar_lines", "polar_lines"}, {"chord", "chord"}, {"width", "width"},
               {"x", "x"}, {"y", "y"}, {"z", "z"}},
              {{"rho", rho}}, {{"force", {"force"}}, {"moment", {"moment"}}});

    net.apply(kernel_leg_point, n + 1, {{"le", "le"}, {"te", "te"}}, {},
              {{"leg", {"leg"}}, {"point", {"leg_point"}}});
    add_induced(net, "at_leg", kernel_ring_velocity, "leg_point", n + 1, n,
                {{"core_fraction", plan.settings.core_fraction}});
    sum_rings(net, "at_leg", n + 1, n);
    net.copy("leg_flow", range(n + 1), "at_leg");
    Combination neighbours, bound;
    for (int section = 0; section <= n; section++) {
        neighbours.push_back({std::max(section - 1, 0), section, 0.5});
        neighbours.push_back({std::min(section, n - 1), section, 0.5});
        if (section < n) bound.push_back({section, section, 1});
        if (section > 0) bound.push_back({section - 1, section, -1});
    }
    net.combine("leg_flow", "inflow", neighbours);
    net.combine("net_circulation", "circulation", bound);
    net.apply(kernel_leg_force, n + 1,
              {{"net_circulation", "net_circulation"}, {"velocity", "leg_flow"}, {"leg", "leg"}},
              {{"rho", rho}}, {{"force", {"leg_force"}}});
    return net;
}

} // namespace

WingCoefficients coefficients(const VortexWing &wing, const WingFlow &flow, double rho,
                              const Vector3d &reference_point, double area,
                              const Vector3d &spanwise) {
    Network net = wire_loads(*wing.plan, rho);
    CompiledNetwork compiled(net, net.field("circulation").offset + wing.plan->n_panels());
    Numbers values = compiled.values();
    net.field("le").write(flow.le, values.data());
    net.field("te").write(flow.te, values.data());
    net.field("inflow").write(flow.inflow, values.data());
    net.field("circulation").write(wing.circulation.transpose(), values.data());
    compiled.run(stages_leading_to(net, {"force", "moment", "leg_force", "leg_point"}),
                 values.data());
    auto read = [&](const char *field) { return net.field(field).read(values.data()); };
    MatrixXd force = read("force"), centre = read("aero_centre");
    MatrixXd leg_force = read("leg_force"), leg_point = read("leg_point");
    Vector3d total = force.rowwise().sum() + leg_force.rowwise().sum();
    Vector3d moment = read("moment").rowwise().sum();
    auto add_moments = [&](const MatrixXd &points, const MatrixXd &forces) {
        for (int k = 0; k < points.cols(); k++) {
            Vector3d arm = points.col(k) - reference_point, acting = forces.col(k);
            moment += arm.cross(acting);
        }
    };
    add_moments(centre, force);
    add_moments(leg_point, leg_force);
    Vector3d inflow = flow.inflow.col(0), drag_dir = inflow.normalized();
    Vector3d lift_dir = inflow.cross(spanwise).normalized();
    double load = 0.5 * rho * inflow.squaredNorm() * area;
    return {.lift = total.dot(lift_dir) / load,
            .drag = total.dot(drag_dir) / load,
            .side = total.dot(lift_dir.cross(drag_dir)) / load,
            .moment = moment / (load * read("chord").maxCoeff())};
}

} // namespace symawe
