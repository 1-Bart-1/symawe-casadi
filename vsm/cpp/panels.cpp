/// Panels between sections, the vortices on them and the velocity those induce.
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "errors.hpp"
#include "instances.hpp"
#include "vortex_step_method.h"
#include "vortices.h"

namespace vsm {
namespace {

using Points = Eigen::Map<Eigen::Matrix3Xd>;
using GivenPoints = Eigen::Map<const Eigen::Matrix3Xd>;

/// The wake each panel leaves in its `inflow`.
struct Wakes {
    std::vector<double> direction, speed;

    Wakes(int n, int n_directions, const double *inflow)
        : direction(slabs(3, n, n_directions)), speed(slabs(1, n, n_directions)) {
        for (int k = 0; k < n; k++)
            if (GivenPoints(inflow, 3, n).col(k).squaredNorm() == 0)
                throw std::invalid_argument("a panel without inflow has no wake");
        add_kernel(kernel_wake, n, n_directions, {{"inflow", {inflow, 3, n, {}}}}, {},
                   {{"wake_dir", {direction.data(), 3, n, {}}}, {"speed", {speed.data(), 1, n, {}}}});
    }
};

/// Every point with every ring, the ring running first.
struct PointsAndRings {
    Indices point, ring;

    PointsAndRings(int n_points, int n) {
        for (int i = 0; i < n_points; i++)
            for (int j = 0; j < n; j++) point.push_back(i), ring.push_back(j);
    }
    int count() const { return point.size(); }
};

/// The numbers of vectors one after the other as arrays per axis, slab by slab.
void write_by_axis(const std::vector<double> &vectors, int count, int n_directions, double *out) {
    for (int direction = 0; direction <= n_directions; direction++)
        for (int axis = 0; axis < 3; axis++)
            for (int k = 0; k < count; k++)
                *out++ = vectors[(size_t(direction) * count + k) * 3 + axis];
}

/// Points between the ends of a panel's legs, as its aerodynamic centre is between those of
/// its bound vortex.
void place_control_points(int n, double along, vsm_panels &panels) {
    Points bound_1(panels.bound_1, 3, n), bound_2(panels.bound_2, 3, n), te_1(panels.te_1, 3, n),
        te_2(panels.te_2, 3, n), control(panels.control_point, 3, n),
        centre(panels.aero_centre, 3, n);
    for (int k = 0; k < n; k++) {
        double share = (centre.col(k) - bound_2.col(k)).norm()
                       / (bound_1.col(k) - bound_2.col(k)).norm();
        control.col(k) = share * (bound_1.col(k) + along * (te_1.col(k) - bound_1.col(k)))
                         + (1 - share) * (bound_2.col(k) + along * (te_2.col(k) - bound_2.col(k)));
    }
}

/// Where the ray from `start` along the unit vector `direction` comes closest to the line
/// through `nodes`, its ends carried on, ahead of `start`; and how far along the line.
std::pair<Vector3d, double> meet(const Vector3d &start, const Vector3d &direction,
                                 const GivenPoints &nodes) {
    int n = nodes.cols() - 1;
    double nearest = INFINITY, passed = 0, at = 0;
    Vector3d found;
    for (int k = 0; k < n; k++) {
        Vector3d edge = nodes.col(k + 1) - nodes.col(k), from = start - nodes.col(k);
        double length = edge.norm(), across = edge.dot(direction);
        if (length < 1e-12) throw std::invalid_argument("two trailing edge points coincide");
        double square = length * length - across * across;
        double share = square > 1e-10 * length * length
                           ? (edge.dot(from) - across * from.dot(direction)) / square
                           : 0;
        share = std::clamp(share, k == 0 ? -INFINITY : 0.0, k == n - 1 ? INFINITY : 1.0);
        Vector3d point = nodes.col(k) + share * edge;
        double ahead = (point - start).dot(direction);
        double distance = (start + ahead * direction - point).norm();
        if (ahead > 0 && distance < nearest)
            nearest = distance, found = point, at = passed + share * length;
        passed += length;
    }
    if (std::isinf(nearest))
        throw std::invalid_argument("a leg does not reach the trailing edge");
    return {found, at};
}

} // namespace
} // namespace vsm

using namespace vsm;

int vsm_make_panels(int n, int n_directions, const double *le, const double *te,
                    double aero_centre, double control_point, vsm_panels *out) {
    return guarded([&] {
        if (n < 1) throw std::invalid_argument("a wing needs a panel");
        Indices left = range(n), right = range(n, 1), before = range(n, -1), after = range(n, 1);
        before.front() = 0, after.back() = n - 1;
        std::vector<double> is_first(n, 0.0), is_last(n, 0.0);
        is_first.front() = is_last.back() = 1;
        size_t slabs_of = 1 + n_directions;
        for (double *vectors : {out->x, out->y, out->z, out->aero_centre, out->control_point,
                                out->bound_1, out->bound_2})
            std::fill_n(vectors, 3 * n * slabs_of, 0.0);
        for (double *scalars : {out->chord, out->width}) std::fill_n(scalars, n * slabs_of, 0.0);
        auto weight = slabs(1, n, n_directions);

        std::map<std::string, Given> edges = {
            {"le_1", {le, 3, n + 1, left}}, {"te_1", {te, 3, n + 1, left}},
            {"le_2", {le, 3, n + 1, right}}, {"te_2", {te, 3, n + 1, right}}};
        add_kernel(kernel_panel_width, n, n_directions, edges, {{"centre_at", aero_centre}},
                   {{"width", {out->width, 1, n, {}}}});
        add_kernel(kernel_chord_weight, n, n_directions,
                   {{"width_before", {out->width, 1, n, before}}, {"width", {out->width, 1, n, {}}},
                    {"width_after", {out->width, 1, n, after}}},
                   {{"is_first", is_first}, {"is_last", is_last}},
                   {{"chord_weight", {weight.data(), 1, n, {}}}});
        edges.insert({"chord_weight", {weight.data(), 1, n, {}}});
        add_kernel(kernel_vortex_panel, n, n_directions, edges,
                   {{"centre_at", aero_centre}, {"control_at", control_point}},
                   {{"x", {out->x, 3, n, {}}}, {"y", {out->y, 3, n, {}}}, {"z", {out->z, 3, n, {}}},
                    {"chord", {out->chord, 1, n, {}}}, {"aero_centre", {out->aero_centre, 3, n, {}}},
                    {"control_point", {out->control_point, 3, n, {}}},
                    {"bound_1", {out->bound_1, 3, n, {}}}, {"bound_2", {out->bound_2, 3, n, {}}}});
        for (size_t slab = 0; slab < slabs_of; slab++) {
            const double *edge = te + slab * 3 * (n + 1);
            std::copy_n(edge, 3 * n, out->te_1 + slab * 3 * n);
            std::copy_n(edge + 3, 3 * n, out->te_2 + slab * 3 * n);
        }
    });
}

int vsm_turn_legs(int n, const double *te_data, double aero_centre, double control_point,
                  const double *direction, vsm_panels *panels) {
    return guarded([&] {
        GivenPoints te(te_data, 3, n + 1), x(panels->x, 3, n), y(panels->y, 3, n),
            z(panels->z, 3, n), bound_1(panels->bound_1, 3, n), bound_2(panels->bound_2, 3, n);
        std::vector<double> arc = {0};
        for (int k = 0; k < n; k++) arc.push_back(arc.back() + panels->width[k]);
        Eigen::Matrix3Xd ends(3, n + 1);
        double before = -INFINITY;
        for (int node = 0; node <= n; node++) {
            Vector3d start = node < n ? bound_1.col(node) : bound_2.col(n - 1);
            int one = std::max(node - 1, 0), other = std::min(node, n - 1);
            Vector3d leg;
            if (direction) {
                Vector3d normal = (z.col(one) + z.col(other)).normalized();
                Vector3d along(direction);
                leg = along - along.dot(normal) * normal;
            } else {
                // the span's direction as it is over the length of a leg to either side, so
                // that the legs do not cross where the bound vortex bends
                double length = (1 - aero_centre) * 0.5
                                * (panels->chord[one] + panels->chord[other]);
                Vector3d span = Vector3d::Zero();
                for (int k = 0; k < n; k++)
                    span += std::max(0.0, std::min(arc[k + 1], arc[node] + length)
                                              - std::max(arc[k], arc[node] - length))
                            * y.col(k);
                if (span.norm() < 1e-12) span = y.col(one) + y.col(other);
                span.normalize();
                Vector3d chordwise = x.col(one) + x.col(other);
                leg = chordwise - chordwise.dot(span) * span;
            }
            if (leg.norm() < 1e-9)
                throw std::invalid_argument("a leg runs along the span or the normal");
            auto [end, at] = meet(start, leg.normalized(), te);
            if (at <= before) throw std::invalid_argument("two legs cross");
            before = at;
            ends.col(node) = end;
        }
        Points(panels->te_1, 3, n) = ends.leftCols(n);
        Points(panels->te_2, 3, n) = ends.rightCols(n);
        place_control_points(n, (control_point - aero_centre) / (1 - aero_centre), *panels);
    });
}

int vsm_filament_velocity(int filament, int n, int n_directions, const double *point,
                          const double *start, const double *end, const double *shape,
                          double *velocity) {
    return guarded([&] {
        const compiled_kernel *kernels[] = {&kernel_bound_velocity, &kernel_leg_velocity,
                                            &kernel_wake_velocity};
        if (filament < VSM_BOUND || filament > VSM_WAKE)
            throw std::invalid_argument("there is no such filament");
        auto out = slabs(3, n, n_directions);
        add_kernel(*kernels[filament], n, n_directions,
                   {{"point", {point, 3, n, {}}}, {"start", {start, 3, n, {}}},
                    {"end", {end, 3, n, {}}}, {"shape", {shape, 1, n, {}}}},
                   {}, {{"velocity", {out.data(), 3, n, {}}}});
        std::ranges::copy(out, velocity);
    });
}

int vsm_induction(int rings, int n_points, int n, int n_directions, const double *point,
                  const vsm_panels *panels, const double *inflow, double core_fraction,
                  double *induction) {
    return guarded([&] {
        if (rings < VSM_WHOLE || rings > VSM_WITHOUT_OWN_2D)
            throw std::invalid_argument("there is no such part of the rings");
        if (rings == VSM_WITHOUT_OWN_2D && n_points != n)
            throw std::invalid_argument("a point that sees no 2-D vortex belongs to a panel");
        Wakes wakes(n, n_directions, inflow);
        PointsAndRings pairs(n_points, n);
        auto velocity = slabs(3, pairs.count(), n_directions);
        bool with_bound = rings != VSM_WITHOUT_BOUND;
        std::map<std::string, Constant> constants;
        if (with_bound) constants.insert({"core_fraction", core_fraction});
        add_kernel(with_bound ? kernel_ring_velocity : kernel_trailed_velocity, pairs.count(),
                   n_directions,
                   {{"point", {point, 3, n_points, pairs.point}},
                    {"bound_1", {panels->bound_1, 3, n, pairs.ring}},
                    {"bound_2", {panels->bound_2, 3, n, pairs.ring}},
                    {"te_1", {panels->te_1, 3, n, pairs.ring}},
                    {"te_2", {panels->te_2, 3, n, pairs.ring}},
                    {"wake_dir", {wakes.direction.data(), 3, n, pairs.ring}},
                    {"speed", {wakes.speed.data(), 1, n, pairs.ring}}},
                   constants, {{"velocity", {velocity.data(), 3, pairs.count(), {}}}});
        if (rings == VSM_WITHOUT_OWN_2D) {
            Indices own;
            for (int k = 0; k < n; k++) own.push_back(k * n + k);
            add_kernel(kernel_self_induction, n, n_directions,
                       {{"point", {point, 3, n, {}}}, {"bound_1", {panels->bound_1, 3, n, {}}},
                        {"bound_2", {panels->bound_2, 3, n, {}}}},
                       {}, {{"velocity", {velocity.data(), 3, pairs.count(), own, {-1.0}}}});
        }
        write_by_axis(velocity, pairs.count(), n_directions, induction);
    });
}

int vsm_curved_bound_induction(int n, int n_directions, const vsm_panels *panels,
                               const double *inflow, double aero_centre, double core_fraction,
                               double *induction) {
    return guarded([&] {
        // the bound vorticity of a thin airfoil, in strips over the chord
        constexpr int STRIPS = 24;
        double shares = 0;
        for (int strip = 0; strip < STRIPS; strip++)
            shares += std::pow(std::cos((strip + 0.5) * M_PI / 2 / STRIPS), 2);
        Wakes wakes(n, n_directions, inflow);
        auto arc = slabs(1, n + 1, n_directions);
        for (int slab = 0; slab <= n_directions; slab++)
            for (int k = 0; k < n; k++)
                arc[slab * (n + 1) + k + 1] = arc[slab * (n + 1) + k] + panels->width[slab * n + k];
        auto next = [](Indices sections) {
            for (int &section : sections) section++;
            return sections;
        };
        PointsAndRings pairs(n, n);
        const Indices &own = pairs.point, &ring = pairs.ring;
        std::vector<double> corners[4];
        for (std::vector<double> &corner : corners) corner = slabs(3, n * n, n_directions);
        add_kernel(kernel_unrolled_ring, n * n, n_directions,
                   {{"point", {panels->aero_centre, 3, n, own}}, {"x", {panels->x, 3, n, own}},
                    {"y", {panels->y, 3, n, own}}, {"arc_own_1", {arc.data(), 1, n + 1, own}},
                    {"arc_own_2", {arc.data(), 1, n + 1, next(own)}},
                    {"arc_1", {arc.data(), 1, n + 1, ring}},
                    {"arc_2", {arc.data(), 1, n + 1, next(ring)}},
                    {"chord", {panels->chord, 1, n, ring}}},
                   {{"centre_at", aero_centre}},
                   {{"bound_1", {corners[0].data(), 3, n * n, {}}},
                    {"bound_2", {corners[1].data(), 3, n * n, {}}},
                    {"te_1", {corners[2].data(), 3, n * n, {}}},
                    {"te_2", {corners[3].data(), 3, n * n, {}}}});

        auto velocity = slabs(3, n * n, n_directions);
        for (int strip = 0; strip < STRIPS; strip++) {
            double phi = (strip + 0.5) * M_PI / 2 / STRIPS;
            double weight = std::pow(std::cos(phi), 2) / shares;
            auto add_spread = [&](const Given &bound_1, const Given &bound_2, const Given &te_1,
                                  const Given &te_2, double sign) {
                add_kernel(kernel_spread_ring, n * n, n_directions,
                           {{"point", {panels->aero_centre, 3, n, own}}, {"bound_1", bound_1},
                            {"bound_2", bound_2}, {"te_1", te_1}, {"te_2", te_2},
                            {"speed", {wakes.speed.data(), 1, n, own}}},
                           {{"core_fraction", core_fraction}, {"centre_at", aero_centre},
                            {"chordwise", std::pow(std::sin(phi), 2)}},
                           {{"velocity", {velocity.data(), 3, n * n, {}, {sign * weight}}}});
            };
            add_spread({panels->bound_1, 3, n, ring}, {panels->bound_2, 3, n, ring},
                       {panels->te_1, 3, n, ring}, {panels->te_2, 3, n, ring}, 1);
            add_spread({corners[0].data(), 3, n * n, {}}, {corners[1].data(), 3, n * n, {}},
                       {corners[2].data(), 3, n * n, {}}, {corners[3].data(), 3, n * n, {}}, -1);
        }
        write_by_axis(velocity, n * n, n_directions, induction);
    });
}
