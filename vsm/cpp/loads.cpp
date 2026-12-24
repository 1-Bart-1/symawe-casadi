/// Circulation, coefficients and forces as C functions.
#include <Eigen/Geometry>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "circulation.hpp"
#include "errors.hpp"
#include "instances.hpp"
#include "vortices.h"

namespace vsm {
namespace {

Polar polar_of(const vsm_polar &given) {
    if (given.n < (given.alpha ? 2 : 1)) throw std::invalid_argument("a polar is empty");
    return {given.n, 1, given.alpha, {given.cl, given.cd, given.cm}};
}

/// The lines the `which` coefficients of the panels follow at `alpha`, as columns of intercept
/// and slope; in a direction the intercept moves with the polar itself.
std::vector<double> lines_of(int n, int n_directions, const vsm_polar *polars, Coefficient which,
                             const double *alpha) {
    auto lines = slabs(2, n, n_directions);
    for (int i = 0; i < n; i++) {
        Line line = polar_of(polars[i]).line(which, alpha[i]);
        lines[2 * i] = line.at, lines[2 * i + 1] = line.slope;
        for (int direction = 1; polars[i].has_derivatives && direction <= n_directions;
             direction++) {
            Polar change = polar_of(polars[i]);
            for (const double *&values : change.values) values += long(direction) * change.n;
            lines[2 * (size_t(direction) * n + i)] = change.value(which, alpha[i]);
        }
    }
    return lines;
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
            width.data(), {}};
    for (int i = 0; i < n; i++) wing.polars.push_back(polar_of(flow.polars[i]));
}

/// Angle, speed and unsmoothed circulation in `n_directions` where the `circulation` changes
/// with them.
struct Response {
    std::vector<double> alpha, speed, target;

    Response(int n, int n_directions, const vsm_wing_flow &flow, const double *circulation)
        : alpha(slabs(1, n, n_directions)), speed(alpha), target(alpha) {
        std::vector<double> velocity(flow.inflow, flow.inflow + 3 * n * (1 + n_directions));
        size_t square = size_t(n) * n;
        for (int slab = 0; slab <= n_directions; slab++)
            for (int axis = 0; axis < 3; axis++)
                for (int i = 0; i < n; i++) {
                    const double *still = flow.induction + square * axis + size_t(n) * i;
                    const double *moved = still + square * 3 * slab;
                    double sum = 0;
                    for (int ring = 0; ring < n; ring++)
                        sum += still[ring] * circulation[slab * n + ring]
                               + (slab ? moved[ring] * circulation[ring] : 0);
                    velocity[3 * (slab * n + i) + axis] += sum;
                }
        if (vsm_section_flow(n, n_directions, velocity.data(), flow.x, flow.z, alpha.data(),
                             speed.data()))
            throw std::runtime_error(last_error);
        auto lift = lines_of(n, n_directions, flow.polars, LIFT, alpha.data());
        add_kernel(kernel_section_circulation, n, n_directions,
                   {{"speed", {speed.data(), 1, n, {}}}, {"chord", {flow.chord, 1, n, {}}},
                    {"alpha", {alpha.data(), 1, n, {}}}, {"lift_line", {lift.data(), 2, n, {}}}},
                   {}, {{"circulation", {target.data(), 1, n, {}}}});
    }
};

/// The derivatives of the solved circulation, angle and speed, behind their values: the
/// circulation stays where nothing is left of its balance.
void follow(int n, int n_directions, const vsm_wing_flow &flow, const WingInFlow &wing,
            double viscosity, double *circulation, double *alpha, double *speed) {
    std::fill_n(circulation + n, size_t(n) * n_directions, 0.0);
    PanelFlow panels(n);
    Numbers wide(panels.target.size(), 0.0);
    std::copy_n(circulation, n, wide.data());
    evaluate(wing, wide.data(), panels);
    Response still(n, n_directions, flow, circulation);
    Smoothing smoothing(wing, viscosity);
    bool smoothed = viscosity > 0 && smoothing.weigh(panels.alpha.data());
    MatrixXd balance = balance_jacobian(wing, circulation, panels,
                                        smoothed ? &smoothing : nullptr, false);
    Eigen::Map<MatrixXd> response(circulation + n, n, n_directions);
    response = Eigen::Map<MatrixXd>(still.target.data() + n, n, n_directions);
    for (int direction = 0; smoothed && direction < n_directions; direction++) {
        const double *chord = flow.chord + size_t(n) * (1 + direction);
        const double *width = flow.width + size_t(n) * (1 + direction);
        double area = 0;
        for (int i = 0; i < n; i++) area += width[i] * flow.chord[i] + flow.width[i] * chord[i];
        for (int i = 0; i < n; i++)
            response(i, direction) +=
                smoothing.difference(circulation, i)
                * (smoothing.weight[i] * (area / smoothing.area
                                          - 2 * width[i] / flow.width[i])
                   + smoothing.by_alpha[i] * still.alpha[n * (1 + direction) + i]);
    }
    response = balance.partialPivLu().solve(response).eval();
    Response solved(n, n_directions, flow, circulation);
    std::copy_n(solved.alpha.data() + n, size_t(n) * n_directions, alpha + n);
    std::copy_n(solved.speed.data() + n, size_t(n) * n_directions, speed + n);
}

} // namespace
} // namespace vsm

using namespace vsm;

int vsm_coefficients(int n, int n_directions, const vsm_polar *polars, const double *alpha,
                     double *cl, double *cd, double *cm) {
    return guarded([&] {
        double *const out[] = {cl, cd, cm};
        for (Coefficient which : {LIFT, DRAG, MOMENT}) {
            auto lines = lines_of(n, n_directions, polars, which, alpha);
            for (int slab = 0; slab <= n_directions; slab++)
                for (int i = 0; i < n; i++)
                    out[which][slab * n + i] =
                        lines[2 * (slab * n + i)] + lines[2 * i + 1] * alpha[slab * n + i];
        }
    });
}

void vsm_default_circulation_settings(vsm_circulation_settings *settings) {
    *settings = {.loop = VSM_RELAXED,
                 .max_iterations = 5000,
                 .tolerance = 1e-6,
                 .smallest_circulation = 0,
                 .unrelaxed = 0,
                 .relaxation = 0.03,
                 .damped = 1,
                 .patience = 0,
                 .improvement = 0.05,
                 .viscosity = 0,
                 .anderson_depth = 5,
                 .anderson_mixing = 1,
                 .pseudo_time_step = 0.03};
}

int vsm_solve_circulation(int n, int n_directions, const vsm_wing_flow *flow,
                          const vsm_circulation_settings *settings, double *circulation,
                          double *alpha, double *speed, vsm_circulation_report *report) {
    return guarded([&] {
        Prepared given(n, *flow);
        PanelFlow panels(n);
        Numbers wide(panels.target.size(), 0.0);
        std::copy_n(circulation, n, wide.data());
        *report = solve(given.wing, *settings, wide.data(), panels);
        std::copy_n(wide.data(), n, circulation);
        std::copy_n(panels.alpha.data(), n, alpha);
        std::copy_n(panels.speed.data(), n, speed);
        if (n_directions)
            follow(n, n_directions, *flow, given.wing, settings->viscosity, circulation, alpha,
                   speed);
    });
}

int vsm_target_circulation(int n, const vsm_wing_flow *flow, double viscosity,
                           const double *alpha, const double *speed, double *target) {
    return guarded([&] {
        auto lift = lines_of(n, 0, flow->polars, LIFT, alpha);
        std::fill_n(target, n, 0.0);
        add_kernel(kernel_section_circulation, n, 0,
                   {{"speed", {speed, 1, n, {}}}, {"chord", {flow->chord, 1, n, {}}},
                    {"alpha", {alpha, 1, n, {}}}, {"lift_line", {lift.data(), 2, n, {}}}},
                   {}, {{"circulation", {target, 1, n, {}}}});
        WingInFlow wing{n, nullptr, nullptr, nullptr, nullptr, flow->chord, flow->width, {}};
        for (int i = 0; i < n; i++) wing.polars.push_back(polar_of(flow->polars[i]));
        Smoothing smoothing(wing, viscosity);
        if (viscosity > 0 && smoothing.weigh(alpha)) smoothing.apply(target);
    });
}

int vsm_relaxation_limit(int n, const vsm_wing_flow *flow, int at_aero_centre, double *limit) {
    return guarded([&] {
        WingInFlow wing{n, nullptr, nullptr, nullptr, nullptr, flow->chord, flow->width, {}};
        for (int i = 0; i < n; i++) wing.polars.push_back(polar_of(flow->polars[i]));
        *limit = relaxation_limit(wing, at_aero_centre);
    });
}

int vsm_section_flow(int n, int n_directions, const double *velocity, const double *x,
                     const double *z, double *alpha, double *speed) {
    return guarded([&] {
        auto chordwise = slabs(1, n, n_directions), normal = chordwise;
        add_kernel(kernel_section_components, n, n_directions,
                   {{"velocity", {velocity, 3, n, {}}}, {"x", {x, 3, n, {}}}, {"z", {z, 3, n, {}}}},
                   {}, {{"chordwise", {chordwise.data(), 1, n, {}}},
                        {"normal", {normal.data(), 1, n, {}}}});
        for (double *out : {alpha, speed}) std::fill_n(out, size_t(n) * (1 + n_directions), 0.0);
        add_kernel(kernel_section_flow, n, n_directions,
                   {{"chordwise", {chordwise.data(), 1, n, {}}},
                    {"normal", {normal.data(), 1, n, {}}}},
                   {}, {{"alpha", {alpha, 1, n, {}}}, {"speed", {speed, 1, n, {}}}});
    });
}

int vsm_make_section_loads(int n, int n_directions, const vsm_panels *panels,
                           const vsm_polar *polars, const double *alpha, const double *speed,
                           const double *direction, const double *velocity,
                           const double *pitch_rate, double rho, double viscosity,
                           vsm_section_loads *out) {
    return guarded([&] {
        auto cm = slabs(1, n, n_directions), still = slabs(3, n, n_directions);
        if (vsm_coefficients(n, n_directions, polars, alpha, out->cl, out->cd, cm.data()))
            throw std::invalid_argument(last_error);
        size_t numbers = size_t(n) * (1 + n_directions);
        for (double *scalars : {out->cm, out->friction_drag, out->friction_span})
            std::fill_n(scalars, numbers, 0.0);
        for (double *vectors : {out->force, out->moment}) std::fill_n(vectors, 3 * numbers, 0.0);
        add_kernel(
            kernel_section_loads, n, n_directions,
            {{"direction", {direction, 1, n, {}}}, {"speed", {speed, 1, n, {}}},
             {"cl", {out->cl, 1, n, {}}}, {"cd", {out->cd, 1, n, {}}}, {"cm", {cm.data(), 1, n, {}}},
             {"velocity", {velocity ? velocity : still.data(), 3, n, {}}},
             {"pitch_rate", {pitch_rate ? pitch_rate : still.data(), 1, n, {}}},
             {"chord", {panels->chord, 1, n, {}}}, {"width", {panels->width, 1, n, {}}},
             {"x", {panels->x, 3, n, {}}}, {"y", {panels->y, 3, n, {}}}, {"z", {panels->z, 3, n, {}}}},
            {{"rho", rho}, {"viscosity", viscosity}, {"with_friction", double(velocity != nullptr)},
             {"with_pitching", double(pitch_rate != nullptr)}},
            {{"cm_flown", {out->cm, 1, n, {}}}, {"friction_drag", {out->friction_drag, 1, n, {}}},
             {"friction_span", {out->friction_span, 1, n, {}}}, {"force", {out->force, 3, n, {}}},
             {"moment", {out->moment, 3, n, {}}}});
    });
}

int vsm_legs(int n, int n_directions, const vsm_panels *panels, double along, double *leg,
             double *point) {
    return guarded([&] {
        auto bound = slabs(3, n + 1, n_directions), te = bound;
        for (int slab = 0; slab <= n_directions; slab++)
            for (int k = 0; k <= n; k++)
                for (int axis = 0; axis < 3; axis++) {
                    size_t to = 3 * (size_t(slab) * (n + 1) + k) + axis;
                    size_t from = 3 * (size_t(slab) * n + std::min(k, n - 1)) + axis;
                    bound[to] = (k < n ? panels->bound_1 : panels->bound_2)[from];
                    te[to] = (k < n ? panels->te_1 : panels->te_2)[from];
                }
        for (double *vectors : {leg, point})
            std::fill_n(vectors, size_t(3) * (n + 1) * (1 + n_directions), 0.0);
        add_kernel(kernel_leg, n + 1, n_directions,
                   {{"bound", {bound.data(), 3, n + 1, {}}}, {"te", {te.data(), 3, n + 1, {}}}},
                   {{"along", along}},
                   {{"leg", {leg, 3, n + 1, {}}}, {"point", {point, 3, n + 1, {}}}});
    });
}

int vsm_leg_forces(int n, int n_directions, const double *leg, const double *inflow,
                   const double *induced, const double *circulation, double rho, double *force) {
    return guarded([&] {
        auto net = slabs(1, n + 1, n_directions);
        std::vector<double> velocity(induced, induced + 3 * (n + 1) * (1 + n_directions));
        for (int slab = 0; slab <= n_directions; slab++)
            for (int k = 0; k <= n; k++) {
                const double *flow = inflow + 3 * n * slab, *gamma = circulation + n * slab;
                int before = std::max(k - 1, 0), after = std::min(k, n - 1);
                net[slab * (n + 1) + k] = (k < n ? gamma[k] : 0) - (k > 0 ? gamma[k - 1] : 0);
                for (int axis = 0; axis < 3; axis++)
                    velocity[3 * (slab * (n + 1) + k) + axis] +=
                        0.5 * (flow[3 * before + axis] + flow[3 * after + axis]);
            }
        std::fill_n(force, size_t(3) * (n + 1) * (1 + n_directions), 0.0);
        add_kernel(kernel_leg_force, n + 1, n_directions,
                   {{"net_circulation", {net.data(), 1, n + 1, {}}},
                    {"velocity", {velocity.data(), 3, n + 1, {}}}, {"leg", {leg, 3, n + 1, {}}}},
                   {{"rho", rho}}, {{"force", {force, 3, n + 1, {}}}});
    });
}

int vsm_trefftz_drag(int n, const vsm_panels *panels, const double *inflow,
                     const double *circulation, double rho, double *drag) {
    return guarded([&] {
        Vector3d wind = Eigen::Map<const Vector3d>(inflow).normalized();
        Eigen::Matrix3Xd trace(3, n + 1); // where the wake crosses the plane
        trace << Eigen::Map<const Eigen::Matrix3Xd>(panels->te_1, 3, n),
            Eigen::Map<const Eigen::Matrix3Xd>(panels->te_2, 3, n).rightCols(1);
        trace -= wind * (wind.transpose() * trace);
        double sum = 0;
        for (int i = 0; i < n; i++) {
            Vector3d middle = 0.5 * (trace.col(i) + trace.col(i + 1)), velocity(0, 0, 0);
            for (int k = 0; k <= n; k++) {
                double net = (k < n ? circulation[k] : 0) - (k > 0 ? circulation[k - 1] : 0);
                Vector3d arm = middle - trace.col(k);
                velocity += net / (2 * M_PI * arm.squaredNorm()) * wind.cross(arm);
            }
            Vector3d segment = trace.col(i) - trace.col(i + 1);
            sum += circulation[i] * velocity.cross(segment).dot(wind);
        }
        *drag = 0.5 * rho * sum;
    });
}

int vsm_cable_drag(int n, const double *end_1, const double *end_2, const double *diameter,
                   const double *inflow, double cd, double cf, double rho, double *force) {
    return guarded([&] {
        std::fill_n(force, 3 * n, 0.0);
        add_kernel(kernel_cable_force, n, 0,
                   {{"end_1", {end_1, 3, n, {}}}, {"end_2", {end_2, 3, n, {}}},
                    {"diameter", {diameter, 1, n, {}}}, {"inflow", {inflow, 3, n, {}}}},
                   {{"cd", cd}, {"cf", cf}, {"rho", rho}}, {{"force", {force, 3, n, {}}}});
    });
}

const char *vsm_last_error(void) { return last_error.c_str(); }
const char *vsm_version(void) { return VSM_VERSION; }
