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
    net.apply(kernel_panel_width, n, edges, {{"centre_at", AERO_CENTRE}},
              {{"width", {"width"}}});
    net.apply(kernel_chord_weight, n,
              {{"width_before", {"width", before}}, {"width", "width"},
               {"width_after", {"width", after}}},
              {{"is_first", is_first}, {"is_last", is_last}},
              {{"chord_weight", {"chord_weight"}}});
    edges.insert({"chord_weight", "chord_weight"});
    net.apply(kernel_vortex_panel, n, edges,
              {{"centre_at", AERO_CENTRE}, {"control_at", CONTROL_POINT}},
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
    net.apply(kernel_section_circulation, n,
              {{"speed", "speed"}, {"chord", "chord"}, {"alpha", "alpha"},
               {"lift_line", "lift_line"}},
              {}, {{"circulation", {"balance"}}});
    net.copy("balance", range(n), "circulation", -1);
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

} // namespace

VortexPlan::VortexPlan(Polars given, VortexSettings settings)
    : polars(std::move(given)), settings(settings),
      network(wire(n_panels(), level_beyond(polars.alpha_grid, {&polars.cl}), settings)),
      compiled(network, network.field("circulation").offset + n_panels()),
      geometry(stages_leading_to(network, LOOP_READS)),
      response(all_but(stages_leading_to(network, SOLVED), geometry)),
      derivative(network, GIVEN, SOLVED) {}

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
    WingInFlow wing{n, at("per_ring.chordwise"), at("per_ring.normal"), at("far.chordwise"),
                    at("far.normal"), at("chord"), at("width"), {}};
    const Polars &polars = plan->polars;
    for (int i = 0; i < n; i++)
        wing.polars.push_back({int(polars.alpha_grid.size()), n, polars.alpha_grid.data(),
                               {&polars.cl(i, 0), &polars.cd(i, 0), &polars.cm(i, 0)}});
    CirculationSettings loop;
    vsm_default_circulation_settings(&loop);
    loop.max_iterations = settings.max_iterations;
    loop.tolerance = settings.rtol;
    loop.smallest_circulation = 1e-3;
    loop.unrelaxed = 1;
    loop.relaxation = settings.relaxation;
    loop.damped = 0;
    PanelFlow panels(n);
    Numbers gamma(circulation.begin(), circulation.end());
    gamma.resize(panels.target.size());
    CirculationReport report = vsm::solve(wing, loop, gamma.data(), panels);
    if (!report.converged)
        throw std::runtime_error(report.iterations == settings.max_iterations
                                     ? "the circulation did not converge in "
                                           + std::to_string(report.iterations) + " iterations"
                                     : "the circulation is not finite in this flow");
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

} // namespace vsm
