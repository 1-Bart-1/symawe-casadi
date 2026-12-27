/// Circulation, coefficients and forces as C functions.
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "circulation.hpp"
#include "errors.hpp"
#include "instances.hpp"
#include "vortices.h"

namespace vsm {

std::string &last_error() {
    thread_local std::string message;
    return message;
}

namespace {

Polar polar_of(const vsm_polar &given) {
    if (given.n < (given.alpha ? 2 : 1)) throw std::invalid_argument("a polar is empty");
    return {given.n, 1, given.alpha, {given.cl, given.cd, given.cm},
            given.stall_angle > 0 ? given.stall_angle : INFINITY};
}

/// The lines the `which` coefficients of the panels follow at `alpha`, `offset` [rad] added to
/// it, as columns of intercept and slope in slabs. The slabs behind the values are how the lines
/// move with the polar itself, and bend as the angle does.
std::vector<double> lines_of(int n, Directions directions, const vsm_polar *polars,
                             Coefficient which, const double *alpha, double offset = 0) {
    auto lines = slabs(2, n, directions);
    int inner = 1 + directions.first;
    for (int i = 0; i < n; i++) {
        Polar polar = polar_of(polars[i]);
        double angle = alpha[i] + offset;
        Line line = polar.line(which, angle);
        lines[2 * i] = line.at + line.slope * offset, lines[2 * i + 1] = line.slope;
        bool moves = polars[i].has_derivatives && !polar.is_stalled(which, angle);
        for (int slab = 1; slab < slab_count(directions); slab++) {
            double *moved = &lines[2 * (size_t(slab) * n + i)];
            if (moves) {
                Polar change = polar;
                for (const double *&values : change.values) values += long(slab) * change.n;
                Line by = change.line(which, angle);
                moved[0] = by.at + by.slope * offset, moved[1] = by.slope;
            }
            int first = slab % inner, second = slab / inner;
            if (first && second)
                moved[0] += line.curvature * alpha[first * n + i] * alpha[second * inner * n + i];
        }
    }
    return lines;
}

/// The `which` coefficients at `alpha` + `offset`.
void write_coefficients(int n, Directions directions, const vsm_polar *polars, Coefficient which,
                        const double *alpha, double offset, double *out) {
    auto lines = lines_of(n, directions, polars, which, alpha, offset);
    for (size_t k = 0; k < lines.size() / 2; k++) out[k] = lines[2 * k];
    for_products(directions, [&](int slab, int one, int other) {
        for (int i = 0; i < n; i++)
            out[slab * n + i] += lines[2 * (one * n + i) + 1] * alpha[other * n + i];
    });
}

/// The given flow in the axes and the lanes the solver works in.
struct Prepared {
    Prepared(int n, const vsm_wing_flow &flow);
    Numbers ring_x, ring_z, far_x, far_z, chord, width;
    WingInFlow wing;
};

Prepared::Prepared(int n, const vsm_wing_flow &flow) {
    if (n < 1) throw std::invalid_argument("a wing needs a panel");
    size_t wide = size_t(blocks_of(n)) * LANES;
    for (Numbers *numbers : {&far_x, &far_z, &chord, &width}) numbers->assign(wide, 0.0);
    for (Numbers *numbers : {&ring_x, &ring_z}) numbers->assign(wide * n, 0.0);
    for (int i = 0; i < n; i++) {
        const double *x = flow.x + 3 * i, *z = flow.z + 3 * i;
        chord[i] = flow.chord[i], width[i] = flow.width[i];
        size_t row = size_t(i / LANES) * n * LANES + i % LANES;
        for (int axis = 0; axis < 3; axis++) {
            far_x[i] += flow.inflow[3 * i + axis] * x[axis];
            far_z[i] += flow.inflow[3 * i + axis] * z[axis];
            const double *per_ring = flow.induction + size_t(n) * (size_t(n) * axis + i);
            for (int ring = 0; ring < n; ring++) {
                ring_x[row + size_t(ring) * LANES] += per_ring[ring] * x[axis];
                ring_z[row + size_t(ring) * LANES] += per_ring[ring] * z[axis];
            }
        }
    }
    wing = {n, ring_x.data(), ring_z.data(), far_x.data(), far_z.data(), chord.data(),
            width.data(), {}, flow.viscosity ? *flow.viscosity : 0};
    for (int i = 0; i < n; i++) wing.polars.push_back(polar_of(flow.polars[i]));
}

/// How the circulation of a wing is out of balance, and the flow it causes, in slabs.
struct Balance {
    std::vector<double> alpha, speed, left;

    Balance(int n, Directions directions, const vsm_wing_flow &flow, const double *circulation,
            const Smoothing *smoothing);
};

Balance::Balance(int n, Directions directions, const vsm_wing_flow &flow,
                 const double *circulation, const Smoothing *smoothing)
    : alpha(slabs(1, n, directions)), speed(alpha), left(alpha) {
    int n_slabs = slab_count(directions);
    std::vector<double> velocity(flow.inflow, flow.inflow + size_t(3) * n * n_slabs);
    if (vsm_add_induced(n, n, directions, flow.induction, circulation, velocity.data())
        || vsm_section_flow(n, directions, velocity.data(), flow.x, flow.z, alpha.data(),
                            speed.data()))
        throw std::runtime_error(last_error());
    auto target = slabs(1, n, directions), weight = target, difference = target;
    auto lift = lines_of(n, directions, flow.polars, LIFT, alpha.data());
    add_kernel({kernel_section_circulation, kernel_section_circulation_tangent}, n, directions,
               {{"speed", {speed.data(), 1, n, {}}}, {"chord", {flow.chord, 1, n, {}}},
                {"alpha", {alpha.data(), 1, n, {}}}, {"lift_line", {lift.data(), 2, n, {}}}},
               {}, {{"circulation", {target.data(), 1, n, {}}}});
    if (smoothing) {
        for (int slab = 0; slab < n_slabs; slab++)
            for (int i = 0; i < n; i++)
                difference[slab * n + i] = smoothing->difference(circulation + slab * n, i);
        auto area = slabs(1, 1, directions), above = target, below = target;
        write_coefficients(n, directions, flow.polars, LIFT, alpha.data(), Smoothing::REACH,
                           above.data());
        write_coefficients(n, directions, flow.polars, LIFT, alpha.data(), -Smoothing::REACH,
                           below.data());
        Indices one(n, 0);
        add_kernel({kernel_panel_area, kernel_panel_area_tangent}, n, directions,
                   {{"width", {flow.width, 1, n, {}}}, {"chord", {flow.chord, 1, n, {}}}}, {},
                   {{"area", {area.data(), 1, 1, one}}});
        add_kernel({kernel_smoothing_weight, kernel_smoothing_weight_tangent}, n, directions,
                   {{"factor", {flow.viscosity, 1, 1, one}}, {"area", {area.data(), 1, 1, one}},
                    {"width", {flow.width, 1, n, {}}}, {"lift_above", {above.data(), 1, n, {}}},
                    {"lift_below", {below.data(), 1, n, {}}}},
                   {{"reach", Smoothing::REACH}}, {{"weight", {weight.data(), 1, n, {}}}});
    }
    add_kernel({kernel_circulation_balance, kernel_circulation_balance_tangent}, n, directions,
               {{"circulation", {circulation, 1, n, {}}}, {"weight", {weight.data(), 1, n, {}}},
                {"difference", {difference.data(), 1, n, {}}},
                {"target", {target.data(), 1, n, {}}}},
               {}, {{"left", {left.data(), 1, n, {}}}});
}

/// The derivatives of the solved circulation, angle and speed, behind their values: the
/// circulation stays where nothing is left of its balance.
void follow(int n, Directions directions, const vsm_wing_flow &flow, const WingInFlow &wing,
            double *circulation, double *alpha, double *speed) {
    size_t n_derivatives = size_t(n) * (slab_count(directions) - 1);
    std::fill_n(circulation + n, n_derivatives, 0.0);
    PanelFlow panels(n);
    Numbers wide(panels.target.size(), 0.0);
    std::copy_n(circulation, n, wide.data());
    evaluate(wing, wide.data(), panels);
    Smoothing smoothing(wing);
    bool smoothed = wing.viscosity > 0 && smoothing.weigh(panels.alpha.data());
    const Smoothing *smooth = smoothed ? &smoothing : nullptr;
    auto balance = balance_jacobian(wing, circulation, panels, smooth, false).partialPivLu();
    // the first of Newton's steps finds the first derivatives, the next the second
    for (int order = 0; order < (directions.second ? 2 : 1); order++) {
        Balance now(n, directions, flow, circulation, smooth);
        Eigen::Map<MatrixXd>(circulation + n, n, n_derivatives / n) -=
            balance.solve(Eigen::Map<MatrixXd>(now.left.data() + n, n, n_derivatives / n));
    }
    Balance solved(n, directions, flow, circulation, smooth);
    std::copy_n(solved.alpha.data() + n, n_derivatives, alpha + n);
    std::copy_n(solved.speed.data() + n, n_derivatives, speed + n);
}

} // namespace
} // namespace vsm

using namespace vsm;

int vsm_coefficients(int n, vsm_directions directions, const vsm_polar *polars, const double *alpha,
                     double *cl, double *cd, double *cm) {
    return guarded([&] {
        write_coefficients(n, directions, polars, LIFT, alpha, 0, cl);
        write_coefficients(n, directions, polars, DRAG, alpha, 0, cd);
        write_coefficients(n, directions, polars, MOMENT, alpha, 0, cm);
    });
}

void vsm_default_circulation_settings(int sequence, vsm_circulation_settings *settings) {
    bool alone = sequence == VSM_ONE_LOOP, as_julia = sequence == VSM_AS_JULIA;
    *settings = {.loop = VSM_RELAXED,
                 .max_iterations = 5000,
                 .anderson_iterations = 5000,
                 .newton_iterations = 5000,
                 .tolerance = 1e-6,
                 .smallest_circulation = 0,
                 .atol = 0,
                 .unrelaxed = as_julia,
                 .relaxation = alone ? 0.03 : 0,
                 .anderson_relaxation = as_julia ? 0.03 : 0,
                 .at_aero_centre = 0,
                 .damped = 1,
                 .patience = 0,
                 .improvement = 0.05,
                 .anderson_depth = 5,
                 .anderson_mixing = 1,
                 .pseudo_time_step = 0.03,
                 .falls_back = 0,
                 .retried_above = alone ? INFINITY : as_julia ? 1e-3 : 0,
                 .physical_only = as_julia};
}

int vsm_solve_circulation(int n, vsm_directions directions, const vsm_wing_flow *flow,
                          const vsm_circulation_settings *settings, double *circulation,
                          double *alpha, double *speed, vsm_circulation_report *report) {
    return guarded([&] {
        Prepared given(n, *flow);
        PanelFlow panels(n);
        Numbers wide(panels.target.size(), 0.0);
        std::copy_n(circulation, n, wide.data());
        auto is_physical = [&](const double *found) {
            std::vector<double> induced(size_t(3) * n, 0.0);
            if (vsm_add_induced(n, n, {}, flow->induction, found, induced.data()))
                throw std::runtime_error(last_error());
            return below_onset(n, induced.data(), flow->inflow);
        };
        *report = solve(given.wing, *settings, wide.data(), panels, is_physical);
        std::copy_n(wide.data(), n, circulation);
        std::copy_n(panels.alpha.data(), n, alpha);
        std::copy_n(panels.speed.data(), n, speed);
        if (directions.first || directions.second)
            follow(n, directions, *flow, given.wing, circulation, alpha, speed);
    });
}

int vsm_target_circulation(int n, const vsm_wing_flow *flow, const double *alpha,
                           const double *speed, double *target) {
    return guarded([&] {
        auto lift = lines_of(n, {}, flow->polars, LIFT, alpha);
        std::fill_n(target, n, 0.0);
        add_kernel({kernel_section_circulation, kernel_section_circulation_tangent}, n, {},
                   {{"speed", {speed, 1, n, {}}}, {"chord", {flow->chord, 1, n, {}}},
                    {"alpha", {alpha, 1, n, {}}}, {"lift_line", {lift.data(), 2, n, {}}}},
                   {}, {{"circulation", {target, 1, n, {}}}});
        WingInFlow wing{n, nullptr, nullptr, nullptr, nullptr, flow->chord, flow->width, {},
                        flow->viscosity ? *flow->viscosity : 0};
        for (int i = 0; i < n; i++) wing.polars.push_back(polar_of(flow->polars[i]));
        Smoothing smoothing(wing);
        if (wing.viscosity > 0 && smoothing.weigh(alpha)) smoothing.apply(target);
    });
}

int vsm_relaxation_limit(int n, const vsm_wing_flow *flow, int at_aero_centre, double *limit) {
    return guarded([&] {
        WingInFlow wing{n, nullptr, nullptr, nullptr, nullptr, flow->chord, flow->width, {}};
        for (int i = 0; i < n; i++) wing.polars.push_back(polar_of(flow->polars[i]));
        *limit = relaxation_limit(wing, at_aero_centre);
    });
}

int vsm_section_flow(int n, vsm_directions directions, const double *velocity, const double *x,
                     const double *z, double *alpha, double *speed) {
    return guarded([&] {
        auto chordwise = slabs(1, n, directions), normal = chordwise;
        add_kernel({kernel_section_components, kernel_section_components_tangent}, n, directions,
                   {{"velocity", {velocity, 3, n, {}}}, {"x", {x, 3, n, {}}}, {"z", {z, 3, n, {}}}},
                   {}, {{"chordwise", {chordwise.data(), 1, n, {}}},
                        {"normal", {normal.data(), 1, n, {}}}});
        for (double *out : {alpha, speed}) std::fill_n(out, chordwise.size(), 0.0);
        add_kernel({kernel_section_flow, kernel_section_flow_tangent}, n, directions,
                   {{"chordwise", {chordwise.data(), 1, n, {}}},
                    {"normal", {normal.data(), 1, n, {}}}},
                   {}, {{"alpha", {alpha, 1, n, {}}}, {"speed", {speed, 1, n, {}}}});
    });
}

int vsm_make_section_loads(int n, vsm_directions directions, const vsm_panels *panels,
                           const vsm_polar *polars, const double *alpha, const double *speed,
                           const double *direction, const double *velocity,
                           const double *pitch_rate, const double *rho, const double *viscosity,
                           vsm_section_loads *out) {
    return guarded([&] {
        auto cm = slabs(1, n, directions), still = slabs(3, n, directions);
        if (vsm_coefficients(n, directions, polars, alpha, out->cl, out->cd, cm.data()))
            throw std::invalid_argument(last_error());
        for (double *scalars : {out->cm, out->friction_drag, out->friction_span})
            std::fill_n(scalars, cm.size(), 0.0);
        for (double *vectors : {out->force, out->moment})
            std::fill_n(vectors, still.size(), 0.0);
        Indices one(n, 0);
        add_kernel(
            {kernel_section_loads, kernel_section_loads_tangent}, n, directions,
            {{"direction", {direction, 1, n, {}}}, {"speed", {speed, 1, n, {}}},
             {"cl", {out->cl, 1, n, {}}}, {"cd", {out->cd, 1, n, {}}},
             {"cm", {cm.data(), 1, n, {}}},
             {"velocity", {velocity ? velocity : still.data(), 3, n, {}}},
             {"pitch_rate", {pitch_rate ? pitch_rate : still.data(), 1, n, {}}},
             {"chord", {panels->chord, 1, n, {}}}, {"width", {panels->width, 1, n, {}}},
             {"x", {panels->x, 3, n, {}}}, {"y", {panels->y, 3, n, {}}},
             {"z", {panels->z, 3, n, {}}},
             {"rho", {rho, 1, 1, one}}, {"viscosity", {viscosity, 1, 1, one}}},
            {{"with_friction", double(velocity != nullptr)},
             {"with_pitching", double(pitch_rate != nullptr)}},
            {{"cm_flown", {out->cm, 1, n, {}}}, {"friction_drag", {out->friction_drag, 1, n, {}}},
             {"friction_span", {out->friction_span, 1, n, {}}}, {"force", {out->force, 3, n, {}}},
             {"moment", {out->moment, 3, n, {}}}});
    });
}

int vsm_legs(int n, vsm_directions directions, const vsm_panels *panels, double along, double *leg,
             double *point) {
    return guarded([&] {
        auto bound = slabs(3, n + 1, directions), te = bound;
        for (int slab = 0; slab < slab_count(directions); slab++)
            for (int k = 0; k <= n; k++)
                for (int axis = 0; axis < 3; axis++) {
                    size_t to = 3 * (size_t(slab) * (n + 1) + k) + axis;
                    size_t from = 3 * (size_t(slab) * n + std::min(k, n - 1)) + axis;
                    bound[to] = (k < n ? panels->bound_1 : panels->bound_2)[from];
                    te[to] = (k < n ? panels->te_1 : panels->te_2)[from];
                }
        for (double *vectors : {leg, point}) std::fill_n(vectors, bound.size(), 0.0);
        add_kernel({kernel_leg, kernel_leg_tangent}, n + 1, directions,
                   {{"bound", {bound.data(), 3, n + 1, {}}}, {"te", {te.data(), 3, n + 1, {}}}},
                   {{"along", along}},
                   {{"leg", {leg, 3, n + 1, {}}}, {"point", {point, 3, n + 1, {}}}});
    });
}

int vsm_leg_forces(int n, vsm_directions directions, const double *leg, const double *inflow,
                   const double *induced, const double *circulation, const double *rho,
                   double *force) {
    return guarded([&] {
        auto net = slabs(1, n + 1, directions);
        std::vector<double> velocity(induced, induced + 3 * net.size());
        for (int slab = 0; slab < slab_count(directions); slab++)
            for (int k = 0; k <= n; k++) {
                const double *flow = inflow + 3 * n * slab, *gamma = circulation + n * slab;
                int before = std::max(k - 1, 0), after = std::min(k, n - 1);
                net[slab * (n + 1) + k] = (k < n ? gamma[k] : 0) - (k > 0 ? gamma[k - 1] : 0);
                for (int axis = 0; axis < 3; axis++)
                    velocity[3 * (slab * (n + 1) + k) + axis] +=
                        0.5 * (flow[3 * before + axis] + flow[3 * after + axis]);
            }
        std::fill_n(force, velocity.size(), 0.0);
        add_kernel({kernel_leg_force, kernel_leg_force_tangent}, n + 1, directions,
                   {{"net_circulation", {net.data(), 1, n + 1, {}}},
                    {"velocity", {velocity.data(), 3, n + 1, {}}}, {"leg", {leg, 3, n + 1, {}}},
                    {"rho", {rho, 1, 1, Indices(n + 1, 0)}}},
                   {}, {{"force", {force, 3, n + 1, {}}}});
    });
}

int vsm_trefftz_drag(int n, vsm_directions directions, const double *te_1, const double *te_2,
                     const double *inflow, const double *circulation, const double *rho,
                     double *drag) {
    return guarded([&] {
        auto trace_1 = slabs(3, n, directions), trace_2 = trace_1;
        for (auto [te, trace] : {std::pair(te_1, &trace_1), {te_2, &trace_2}})
            add_kernel({kernel_wake_trace, kernel_wake_trace_tangent}, n, directions,
                       {{"te", {te, 3, n, {}}}, {"inflow", {inflow, 3, 1, Indices(n, 0)}}}, {},
                       {{"trace", {trace->data(), 3, n, {}}}});
        PointsAndRings pairs(n, n);
        Indices one(pairs.count(), 0);
        std::fill_n(drag, slab_count(directions), 0.0);
        add_kernel({kernel_trefftz_share, kernel_trefftz_share_tangent}, pairs.count(), directions,
                   {{"own_1", {trace_1.data(), 3, n, pairs.point}},
                    {"own_2", {trace_2.data(), 3, n, pairs.point}},
                    {"trace_1", {trace_1.data(), 3, n, pairs.ring}},
                    {"trace_2", {trace_2.data(), 3, n, pairs.ring}},
                    {"inflow", {inflow, 3, 1, one}},
                    {"own_circulation", {circulation, 1, n, pairs.point}},
                    {"circulation", {circulation, 1, n, pairs.ring}}, {"rho", {rho, 1, 1, one}}},
                   {}, {{"drag", {drag, 1, 1, one}}});
    });
}

int vsm_cable_drag(int n, vsm_directions directions, const double *end_1, const double *end_2,
                   const double *diameter, const double *inflow, double cd, double cf,
                   const double *rho, double *force) {
    return guarded([&] {
        std::fill_n(force, size_t(3) * n * slab_count(directions), 0.0);
        add_kernel({kernel_cable_force, kernel_cable_force_tangent}, n, directions,
                   {{"end_1", {end_1, 3, n, {}}}, {"end_2", {end_2, 3, n, {}}},
                    {"diameter", {diameter, 1, n, {}}}, {"inflow", {inflow, 3, n, {}}},
                    {"rho", {rho, 1, 1, Indices(n, 0)}}},
                   {{"cd", cd}, {"cf", cf}}, {{"force", {force, 3, n, {}}}});
    });
}

const char *vsm_last_error(void) { return last_error().c_str(); }
const char *vsm_version(void) { return VSM_VERSION; }
