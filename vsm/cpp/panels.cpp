/// Panels between sections, the vortices on them and the velocity those induce.
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "circulation.hpp"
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

    Wakes(int n, Directions directions, const double *inflow)
        : direction(slabs(3, n, directions)), speed(slabs(1, n, directions)) {
        for (int k = 0; k < n; k++)
            if (GivenPoints(inflow, 3, n).col(k).squaredNorm() == 0)
                throw std::invalid_argument("a panel without inflow has no wake");
        add_kernel({kernel_wake, kernel_wake_tangent}, n, directions,
                   {{"inflow", {inflow, 3, n, {}}}}, {},
                   {{"wake_dir", {direction.data(), 3, n, {}}},
                    {"speed", {speed.data(), 1, n, {}}}});
    }
};

/// The numbers of vectors one after the other as arrays per axis, slab by slab.
void write_by_axis(const std::vector<double> &vectors, int count, double *out) {
    for (size_t slab = 0; slab < vectors.size(); slab += 3 * size_t(count))
        for (int axis = 0; axis < 3; axis++)
            for (int k = 0; k < count; k++) *out++ = vectors[slab + 3 * k + axis];
}

/// Which edge of the line through the `n` + 1 `nodes` each of as many rays from `start` along
/// `direction` comes closest to ahead of its start, the first of those that it crosses.
Indices edges_met(int n, const double *start, const double *direction, const double *nodes,
                  const std::vector<double> &is_first, const std::vector<double> &is_last) {
    PointsAndRings pairs(n + 1, n);
    const Indices &ray = pairs.point, &edge = pairs.ring;
    int count = pairs.count();
    auto ahead = slabs(1, count, {}), distance = ahead, from_node = ahead, length = ahead;
    add_kernel({kernel_edge_meeting, kernel_edge_meeting_tangent}, count, {},
               {{"start", {start, 3, n + 1, ray}}, {"direction", {direction, 3, n + 1, ray}},
                {"node_1", {nodes, 3, n + 1, edge}}, {"node_2", {nodes + 3, 3, n + 1, edge}}},
               {{"is_first", pick(is_first, edge)}, {"is_last", pick(is_last, edge)}},
               {{"ahead", {ahead.data(), 1, count, {}}},
                {"distance", {distance.data(), 1, count, {}}},
                {"from_node", {from_node.data(), 1, count, {}}},
                {"length", {length.data(), 1, count, {}}}});
    if (*std::ranges::min_element(length) < 1e-12)
        throw std::invalid_argument("two trailing edge points coincide");
    double rounding = 1e-10 * std::accumulate(length.begin(), length.begin() + n, 0.0);
    Indices met;
    double before = -INFINITY; // how far along the line the last ray met it
    for (int k = 0; k <= n; k++) {
        double nearest = INFINITY, reached = INFINITY, passed = 0, at = 0;
        met.push_back(-1);
        for (int pair = k * n; pair < (k + 1) * n; passed += length[pair++]) {
            double farther = distance[pair] - nearest;
            if (ahead[pair] <= 0 || farther > rounding) continue;
            if (farther > -rounding && ahead[pair] >= reached) continue;
            nearest = distance[pair], reached = ahead[pair];
            at = passed + from_node[pair], met.back() = edge[pair];
        }
        if (met.back() < 0) throw std::invalid_argument("a leg does not reach the trailing edge");
        if (at <= before) throw std::invalid_argument("two legs cross");
        before = at;
    }
    return met;
}

/// For each of the `n` + 1 sections, the numbers of the panels on both sides of it added up; a
/// section at an end counts its panel twice.
std::vector<double> sum_beside(int n, Directions directions, const double *vectors) {
    auto sum = slabs(3, n + 1, directions);
    for (int slab = 0; slab < slab_count(directions); slab++)
        for (int node = 0; node <= n; node++)
            for (int panel : {std::max(node - 1, 0), std::min(node, n - 1)})
                for (int axis = 0; axis < 3; axis++)
                    sum[3 * (slab * (n + 1) + node) + axis] +=
                        vectors[3 * (slab * n + panel) + axis];
    return sum;
}

/// The arc length along the bound vortex up to each of the `n` + 1 sections.
std::vector<double> arc_of(int n, Directions directions, const double *width) {
    auto arc = slabs(1, n + 1, directions);
    for (int slab = 0; slab < slab_count(directions); slab++)
        for (int k = 0; k < n; k++)
            arc[slab * (n + 1) + k + 1] = arc[slab * (n + 1) + k] + width[slab * n + k];
    return arc;
}

/// The direction of the span about each section, as it is over the length of a leg to either
/// side, so that legs square to it do not cross where the bound vortex bends.
std::vector<double> span_about_sections(int n, Directions directions, const vsm_panels &panels,
                                        double aero_centre) {
    auto arc = arc_of(n, directions, panels.width), span = slabs(3, n + 1, directions);
    PointsAndRings pairs(n + 1, n);
    Indices before, after, next = pairs.ring;
    for (int section : pairs.point) {
        before.push_back(std::max(section - 1, 0));
        after.push_back(std::min(section, n - 1));
    }
    for (int &section : next) section++;
    add_kernel({kernel_span_about_section, kernel_span_about_section_tangent}, pairs.count(),
               directions,
               {{"arc_1", {arc.data(), 1, n + 1, pairs.ring}},
                {"arc_2", {arc.data(), 1, n + 1, next}},
                {"arc", {arc.data(), 1, n + 1, pairs.point}},
                {"chord_1", {panels.chord, 1, n, before}},
                {"chord_2", {panels.chord, 1, n, after}}, {"y", {panels.y, 3, n, pairs.ring}}},
               {{"centre_at", aero_centre}}, {{"span", {span.data(), 3, n + 1, pairs.point}}});
    auto beside = sum_beside(n, directions, panels.y);
    for (int node = 0; node <= n; node++)
        if (GivenPoints(span.data(), 3, n + 1).col(node).norm() < 1e-12)
            for (size_t at = 3 * node; at < span.size(); at += 3 * (n + 1))
                std::copy_n(&beside[at], 3, &span[at]);
    return span;
}

} // namespace
} // namespace vsm

using namespace vsm;

int vsm_make_panels(int n, vsm_directions directions, const double *le, const double *te,
                    double aero_centre, double control_point, vsm_panels *out) {
    return guarded([&] {
        if (n < 1) throw std::invalid_argument("a wing needs a panel");
        Indices left = range(n), right = range(n, 1), before = range(n, -1), after = range(n, 1);
        before.front() = 0, after.back() = n - 1;
        std::vector<double> is_first(n, 0.0), is_last(n, 0.0);
        is_first.front() = is_last.back() = 1;
        size_t slabs_of = slab_count(directions);
        for (double *vectors : {out->x, out->y, out->z, out->aero_centre, out->control_point,
                                out->bound_1, out->bound_2})
            std::fill_n(vectors, 3 * n * slabs_of, 0.0);
        for (double *scalars : {out->chord, out->width}) std::fill_n(scalars, n * slabs_of, 0.0);
        auto weight = slabs(1, n, directions);

        std::map<std::string, Given> edges = {
            {"le_1", {le, 3, n + 1, left}}, {"te_1", {te, 3, n + 1, left}},
            {"le_2", {le, 3, n + 1, right}}, {"te_2", {te, 3, n + 1, right}}};
        add_kernel({kernel_panel_width, kernel_panel_width_tangent}, n, directions, edges,
                   {{"centre_at", aero_centre}},
                   {{"width", {out->width, 1, n, {}}}});
        add_kernel({kernel_chord_weight, kernel_chord_weight_tangent}, n, directions,
                   {{"width_before", {out->width, 1, n, before}}, {"width", {out->width, 1, n, {}}},
                    {"width_after", {out->width, 1, n, after}}},
                   {{"is_first", is_first}, {"is_last", is_last}},
                   {{"chord_weight", {weight.data(), 1, n, {}}}});
        edges.insert({"chord_weight", {weight.data(), 1, n, {}}});
        add_kernel({kernel_vortex_panel, kernel_vortex_panel_tangent}, n, directions, edges,
                   {{"centre_at", aero_centre}, {"control_at", control_point}},
                   {{"x", {out->x, 3, n, {}}}, {"y", {out->y, 3, n, {}}}, {"z", {out->z, 3, n, {}}},
                    {"chord", {out->chord, 1, n, {}}},
                    {"aero_centre", {out->aero_centre, 3, n, {}}},
                    {"control_point", {out->control_point, 3, n, {}}},
                    {"bound_1", {out->bound_1, 3, n, {}}}, {"bound_2", {out->bound_2, 3, n, {}}}});
        for (size_t slab = 0; slab < slabs_of; slab++) {
            const double *edge = te + slab * 3 * (n + 1);
            std::copy_n(edge, 3 * n, out->te_1 + slab * 3 * n);
            std::copy_n(edge + 3, 3 * n, out->te_2 + slab * 3 * n);
        }
    });
}

int vsm_turn_legs(int n, vsm_directions directions, const double *te, double aero_centre,
                  double control_point, const double *direction, vsm_panels *panels) {
    return guarded([&] {
        int n_slabs = slab_count(directions);
        std::vector<double> along, normal;
        if (direction) {
            for (int slab = 0; slab < n_slabs; slab++)
                for (int node = 0; node <= n; node++)
                    along.insert(along.end(), direction + 3 * slab, direction + 3 * slab + 3);
            normal = sum_beside(n, directions, panels->z);
        } else {
            along = sum_beside(n, directions, panels->x);
            normal = span_about_sections(n, directions, *panels, aero_centre);
        }
        auto start = slabs(3, n + 1, directions), leg = start, end = start;
        auto length = slabs(1, n + 1, directions);
        for (int slab = 0; slab < n_slabs; slab++) {
            double *to = &start[size_t(3) * (n + 1) * slab];
            std::copy_n(panels->bound_1 + size_t(3) * n * slab, 3 * n, to);
            std::copy_n(panels->bound_2 + size_t(3) * n * (slab + 1) - 3, 3, to + 3 * n);
        }
        add_kernel({kernel_leg_direction, kernel_leg_direction_tangent}, n + 1, directions,
                   {{"along", {along.data(), 3, n + 1, {}}},
                    {"normal", {normal.data(), 3, n + 1, {}}}}, {},
                   {{"direction", {leg.data(), 3, n + 1, {}}},
                    {"length", {length.data(), 1, n + 1, {}}}});
        if (!std::all_of(length.begin(), length.begin() + n + 1,
                         [](double each) { return each >= 1e-9; }))
            throw std::invalid_argument("a leg runs along the span or the normal");
        std::vector<double> is_first(n, 0.0), is_last(n, 0.0);
        is_first.front() = is_last.back() = 1;
        Indices edge = edges_met(n, start.data(), leg.data(), te, is_first, is_last), next = edge;
        for (int &node : next) node++;
        add_kernel({kernel_edge_meeting, kernel_edge_meeting_tangent}, n + 1, directions,
                   {{"start", {start.data(), 3, n + 1, {}}},
                    {"direction", {leg.data(), 3, n + 1, {}}}, {"node_1", {te, 3, n + 1, edge}},
                    {"node_2", {te, 3, n + 1, next}}},
                   {{"is_first", pick(is_first, edge)}, {"is_last", pick(is_last, edge)}},
                   {{"point", {end.data(), 3, n + 1, {}}}});
        for (int slab = 0; slab < n_slabs; slab++) {
            const double *ends = &end[size_t(3) * (n + 1) * slab];
            std::copy_n(ends, 3 * n, panels->te_1 + size_t(3) * n * slab);
            std::copy_n(ends + 3, 3 * n, panels->te_2 + size_t(3) * n * slab);
        }
        std::fill_n(panels->control_point, size_t(3) * n * n_slabs, 0.0);
        add_kernel({kernel_point_between_legs, kernel_point_between_legs_tangent}, n, directions,
                   {{"aero_centre", {panels->aero_centre, 3, n, {}}},
                    {"bound_1", {panels->bound_1, 3, n, {}}},
                    {"bound_2", {panels->bound_2, 3, n, {}}}, {"te_1", {panels->te_1, 3, n, {}}},
                    {"te_2", {panels->te_2, 3, n, {}}}},
                   {{"along", (control_point - aero_centre) / (1 - aero_centre)}},
                   {{"point", {panels->control_point, 3, n, {}}}});
    });
}

int vsm_filament_velocity(int filament, int n, vsm_directions directions, const double *point,
                          const double *start, const double *end, const double *shape,
                          double *velocity) {
    return guarded([&] {
        const DifferentiableKernel kernels[] = {
            {kernel_bound_velocity, kernel_bound_velocity_tangent},
            {kernel_leg_velocity, kernel_leg_velocity_tangent},
            {kernel_wake_velocity, kernel_wake_velocity_tangent}};
        if (filament < VSM_BOUND || filament > VSM_WAKE)
            throw std::invalid_argument("there is no such filament");
        auto out = slabs(3, n, directions);
        add_kernel(kernels[filament], n, directions,
                   {{"point", {point, 3, n, {}}}, {"start", {start, 3, n, {}}},
                    {"end", {end, 3, n, {}}}, {"shape", {shape, 1, n, {}}}},
                   {}, {{"velocity", {out.data(), 3, n, {}}}});
        std::ranges::copy(out, velocity);
    });
}

int vsm_induction(int rings, int n_points, int n, vsm_directions directions, const double *point,
                  const vsm_panels *panels, const double *inflow, const double *core_fraction,
                  double *induction) {
    return guarded([&] {
        if (rings < VSM_WHOLE || rings > VSM_WITHOUT_OWN_2D)
            throw std::invalid_argument("there is no such part of the rings");
        if (rings == VSM_WITHOUT_OWN_2D && n_points != n)
            throw std::invalid_argument("a point that sees no 2-D vortex belongs to a panel");
        Wakes wakes(n, directions, inflow);
        PointsAndRings pairs(n_points, n);
        auto velocity = slabs(3, pairs.count(), directions);
        std::map<std::string, Added> sum = {{"velocity", {velocity.data(), 3, pairs.count(), {}}}};
        Given points = {point, 3, n_points, pairs.point},
              bound_1 = {panels->bound_1, 3, n, pairs.ring},
              bound_2 = {panels->bound_2, 3, n, pairs.ring};
        add_kernel({kernel_trailed_velocity, kernel_trailed_velocity_tangent,
                    &kernel_trailed_velocity_far},
                   pairs.count(), directions,
                   {{"point", points}, {"bound_1", bound_1}, {"bound_2", bound_2},
                    {"te_1", {panels->te_1, 3, n, pairs.ring}},
                    {"te_2", {panels->te_2, 3, n, pairs.ring}},
                    {"wake_dir", {wakes.direction.data(), 3, n, pairs.ring}},
                    {"speed", {wakes.speed.data(), 1, n, pairs.ring}}},
                   {}, sum);
        if (rings != VSM_WITHOUT_BOUND)
            add_kernel({kernel_bound_velocity, kernel_bound_velocity_tangent,
                        &kernel_bound_velocity_far},
                       pairs.count(), directions,
                       {{"point", points}, {"start", bound_2}, {"end", bound_1},
                        {"shape", {core_fraction, 1, 1, Indices(pairs.count(), 0)}}},
                       {}, sum);
        if (rings == VSM_WITHOUT_OWN_2D) {
            Indices own;
            for (int k = 0; k < n; k++) own.push_back(k * n + k);
            add_kernel({kernel_self_induction, kernel_self_induction_tangent}, n, directions,
                       {{"point", {point, 3, n, {}}}, {"bound_1", {panels->bound_1, 3, n, {}}},
                        {"bound_2", {panels->bound_2, 3, n, {}}}},
                       {}, {{"velocity", {velocity.data(), 3, pairs.count(), own, {-1.0}}}});
        }
        write_by_axis(velocity, pairs.count(), induction);
    });
}

int vsm_add_induced(int n_points, int n, vsm_directions directions, const double *induction,
                    const double *circulation, double *velocity) {
    return guarded([&] {
        size_t per_axis = size_t(n) * n_points;
        for_products(directions, [&](int slab, int of_induction, int of_circulation) {
            Eigen::Map<const Eigen::VectorXd> gamma(circulation + size_t(n) * of_circulation, n);
            for (int axis = 0; axis < 3; axis++)
                Points(velocity + size_t(3) * n_points * slab, 3, n_points).row(axis).noalias() +=
                    gamma.transpose()
                    * Eigen::Map<const MatrixXd>(
                        induction + per_axis * (3 * size_t(of_induction) + axis), n, n_points);
        });
    });
}

int vsm_chord_strips(int n_strips, double *chordwise, double *share) {
    return guarded([&] {
        if (n_strips < 1) throw std::invalid_argument("a chord has one strip or more");
        for (const ChordStrip &strip : chord_strips(n_strips))
            *chordwise++ = strip.chordwise, *share++ = strip.share;
    });
}

int vsm_curved_bound_induction(int n, vsm_directions directions, const vsm_panels *panels,
                               const double *inflow, double aero_centre,
                               const double *core_fraction, int n_strips,
                               const double *chordwise, const double *share,
                               double *induction) {
    return guarded([&] {
        std::vector<ChordStrip> strips = chord_strips();
        if (n_strips) {
            strips.clear();
            for (int k = 0; k < n_strips; k++) strips.push_back({chordwise[k], share[k]});
        }
        Wakes wakes(n, directions, inflow);
        auto arc = arc_of(n, directions, panels->width);
        auto next = [](Indices sections) {
            for (int &section : sections) section++;
            return sections;
        };
        PointsAndRings pairs(n, n);
        const Indices &own = pairs.point, &ring = pairs.ring;
        std::vector<double> corners[4];
        for (std::vector<double> &corner : corners) corner = slabs(3, n * n, directions);
        add_kernel({kernel_unrolled_ring, kernel_unrolled_ring_tangent}, n * n, directions,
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

        auto velocity = slabs(3, n * n, directions);
        for (const ChordStrip &strip : strips) {
            auto add_spread = [&](const Given &bound_1, const Given &bound_2, const Given &te_1,
                                  const Given &te_2, double sign) {
                add_kernel({kernel_spread_ring, kernel_spread_ring_tangent}, n * n, directions,
                           {{"point", {panels->aero_centre, 3, n, own}}, {"bound_1", bound_1},
                            {"bound_2", bound_2}, {"te_1", te_1}, {"te_2", te_2},
                            {"speed", {wakes.speed.data(), 1, n, own}},
                            {"core_fraction", {core_fraction, 1, 1, Indices(n * n, 0)}}},
                           {{"centre_at", aero_centre}, {"chordwise", strip.chordwise}},
                           {{"velocity", {velocity.data(), 3, n * n, {}, {sign * strip.share}}}});
            };
            add_spread({panels->bound_1, 3, n, ring}, {panels->bound_2, 3, n, ring},
                       {panels->te_1, 3, n, ring}, {panels->te_2, 3, n, ring}, 1);
            add_spread({corners[0].data(), 3, n * n, {}}, {corners[1].data(), 3, n * n, {}},
                       {corners[2].data(), 3, n * n, {}}, {corners[3].data(), 3, n * n, {}}, -1);
        }
        write_by_axis(velocity, n * n, induction);
    });
}
