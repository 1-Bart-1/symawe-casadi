#include "panels.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

#include "transforms.hpp"
#include "wing.h"

namespace symawe {
namespace {

using Eigen::Matrix2Xd;

constexpr double FRAME_TOLERANCE = 2; ///< chords a node of a contour may be from its point
constexpr double SMALLEST_EDGE = 1e-15; ///< of a contour [chords] that has a direction

int next_of(int node, int n) { return node + 1 < n ? node + 1 : 0; }
int before(int node, int n) { return node > 0 ? node - 1 : n - 1; }

/// Half the way from each node's neighbour before it to the one after it.
Matrix2Xd edges(const Contour &contour) {
    int n = contour.x.size();
    Matrix2Xd found(2, n);
    for (int k = 0; k < n; k++) {
        int ahead = next_of(k, n), behind = before(k, n);
        found.col(k) << contour.x[ahead] - contour.x[behind], contour.y[ahead] - contour.y[behind];
    }
    return 0.5 * found;
}

/// The force of the pressure and friction at every node, chordwise and normal, over the dynamic
/// pressure on the section's chord.
Matrix2Xd tractions(const SurfaceState &surface) {
    const VectorXd &x = surface.contour.x, &y = surface.contour.y;
    int n = x.size();
    double twice_area = 0;
    for (int k = 0; k < n; k++)
        twice_area += x[k] * y[next_of(k, n)] - x[next_of(k, n)] * y[k];
    double winding = twice_area >= 0 ? 1 : -1;
    Matrix2Xd forces = Matrix2Xd::Zero(2, n), along = edges(surface.contour);
    for (int k = 0; k < n; k++) {
        Eigen::Vector2d edge = along.col(k);
        if (edge.norm() < SMALLEST_EDGE) continue;
        Eigen::Vector2d outward = winding * Eigen::Vector2d(edge.y(), -edge.x());
        forces.col(k) = surface.cf[k] * (edge.x() >= 0 ? 1 : -1) * edge - surface.cp[k] * outward;
    }
    return forces;
}

/// Share of each node in what a panel's force has on top of its pressure: that of its edge in
/// the additional lift of a thin section.
VectorXd residual_shares(const Contour &contour) {
    VectorXd shares = edges(contour).colwise().norm();
    for (int k = 0; k < shares.size(); k++) {
        double place = std::clamp(contour.x[k], 0.0, 1.0);
        shares[k] *= std::sqrt((1 - place) / std::max(place, 1e-3));
    }
    return shares / shares.sum();
}

/// Share of each node in a couple: the lift sin(2 theta) of a thin section, x = (1 - cos
/// theta) / 2, and a constant, which add up to 0 and to a moment of -1 chord.
VectorXd couple_shares(const Contour &contour) {
    Eigen::ArrayXd place = contour.x.array().max(0).min(1);
    Eigen::ArrayXd shape = (2 * (1 - 2 * place).acos()).sin();
    double n = place.size();
    double scale = n / (shape.sum() * place.sum() - n * (place * shape).sum());
    if (!std::isfinite(scale)) throw std::invalid_argument("a contour is too short for a couple");
    return scale * (shape - shape.mean());
}

/// The section of every panel, a mean of those of its ends, each a blend of its struts' where
/// the mesh has only these.
std::vector<SectionAero> sections_of(const AeroMesh &mesh) {
    bool is_refined = int(mesh.surfaces.size()) == mesh.n_panels() + 1;
    auto at = [&](int section) {
        const auto &surfaces = mesh.surfaces;
        if (is_refined) return *surfaces[section];
        int left = mesh.strut_left[section];
        return surfaces[left]->blended(*surfaces[left + 1], mesh.strut_weight[section]);
    };
    std::vector<SectionAero> sections;
    for (int k = 0; k < mesh.n_panels(); k++) sections.push_back(at(k).blended(at(k + 1), 0.5));
    return sections;
}

} // namespace

PlacedPanels::PlacedPanels(const KiteSystem &system, int index) {
    const Wing &wing = system.wings[index];
    const AeroMesh &mesh = *wing.mesh;
    std::vector<Vector3d> pos = column(system.points, &Point::pos);
    int body = wing.body;
    axes = body < 0 ? fitted_axes(wing, pos)
                    : quaternion_of(system.bodies[body].quat).toRotationMatrix();
    int n = mesh.n_panels();
    for (auto [edge, points, offset] : {std::tuple(&le, &mesh.strut_le, &mesh.le_offset_b),
                                        std::tuple(&te, &mesh.strut_te, &mesh.te_offset_b)}) {
        *edge = *offset;
        for (int section = 0; section <= n; section++) {
            int left = mesh.strut_left[section];
            double weight = mesh.strut_weight[section];
            edge->col(section) += seen(weight * pos[(*points)[left]]
                                       + (1 - weight) * pos[(*points)[left + 1]]);
        }
    }
    static_cast<PanelRow &>(*this) = PanelRow(le, te, mesh.chord_weight);
}

PanelRow::PanelRow(Eigen::Matrix3Xd le_, Eigen::Matrix3Xd te_,
                   const std::vector<double> &chord_weight)
    : le(std::move(le_)), te(std::move(te_)) {
    int n = chord_weight.size();
    MatrixXd panels = evaluate(
        kernel_placed_panel,
        {le.leftCols(n), te.leftCols(n), le.rightCols(n), te.rightCols(n),
         Eigen::Map<const Eigen::RowVectorXd>(chord_weight.data(), n), MatrixXd::Zero(1, n)});
    auto of = [&](const char *name) {
        auto [first, size] = output_rows(kernel_placed_panel, name);
        return panels.middleRows(first, size);
    };
    chordwise = of("chordwise"), normal = of("normal");
    MatrixXd chords = of("chord");
    chord.assign(chords.data(), chords.data() + n);
}

Vector3d PanelRow::middle(int k, double share) const {
    return (1 - share) * (le.col(k) + le.col(k + 1)) / 2 + share * (te.col(k) + te.col(k + 1)) / 2;
}

Vector2d PanelRow::in_chords(int k, const Vector3d &pos) const {
    Vector3d offset = (pos - middle(k, 0)) / chord[k];
    return {offset.dot(chordwise.col(k)), offset.dot(normal.col(k))};
}

double PlacedPanels::projected_area() const {
    double area = 0;
    for (size_t k = 0; k < chord.size(); k++)
        area += 0.5 * std::fabs((te.col(k + 1) - le.col(k)).cross(te.col(k) - le.col(k + 1)).z());
    return area;
}

StrutPlace place_among_struts(const AeroMesh &mesh, int panel) {
    auto place = [&](int section) {
        return mesh.strut_left[section] + 1 - mesh.strut_weight[section];
    };
    double centre = (place(panel) + place(panel + 1)) / 2;
    int near = std::clamp<int>(centre, 0, mesh.strut_le.size() - 1);
    return {near, std::clamp(centre - near, 0.0, 1.0)};
}

std::vector<std::vector<int>> ribs_of(const KiteSystem &system, int index) {
    constexpr double ALIKE = 1e-9; ///< [m]
    const Wing &wing = system.wings[index];
    const AeroMesh &mesh = *wing.mesh;
    std::vector<std::vector<int>> ribs;
    for (size_t strut = 0; strut < mesh.strut_le.size(); strut++) {
        std::vector<int> edges = {mesh.strut_le[strut], mesh.strut_te[strut]};
        auto has_both = [&](const std::vector<int> &chord) {
            return std::ranges::all_of(
                edges, [&](int edge) { return std::ranges::count(chord, edge) > 0; });
        };
        auto station = std::ranges::find_if(wing.chords, has_both);
        std::vector<int> rib;
        for (int point : station == wing.chords.end() ? edges : *station) {
            auto is_alike = [&](int other) {
                return (system.points[other].pos - system.points[point].pos).norm() < ALIKE;
            };
            if (std::ranges::none_of(rib, is_alike)) rib.push_back(point);
        }
        ribs.push_back(rib);
    }
    return ribs;
}

std::vector<int> nearest_flaps(const KiteSystem &system, int index,
                               const PlacedPanels &placed) {
    const Vector3d &spanwise = system.wings[index].mesh->spanwise_b;
    std::vector<int> own;
    std::vector<double> flaps;
    for (size_t k = 0; k < system.flaps.size(); k++) {
        const Flap &flap = system.flaps[k];
        if (flap.wing != index) continue;
        own.push_back(k);
        Vector3d hinge = flap.body_a < 0 ? system.points[flap.points[1]].pos
                                         : Vector3d((system.bodies[flap.body_a].pos
                                                     + system.bodies[flap.body_b].pos) / 2);
        flaps.push_back(spanwise.dot(placed.seen(hinge)));
    }
    std::vector<int> nearest;
    for (size_t k = 0; k < placed.chord.size(); k++) {
        double panel = spanwise.dot(placed.middle(k, 0.5));
        auto distance = [&](double flap) { return std::fabs(flap - panel); };
        nearest.push_back(own[std::ranges::min_element(flaps, {}, distance) - flaps.begin()]);
    }
    return nearest;
}

SurfaceMap::SurfaceMap(const KiteSystem &system, int index, const PlacedPanels &placed)
    : sections(sections_of(*system.wings[index].mesh)) {
    const AeroMesh &mesh = *system.wings[index].mesh;
    std::vector<std::vector<int>> ribs = ribs_of(system, index);
    for (int k = 0; k < mesh.n_panels(); k++) {
        Contour rest = sections[k].at(0, 0).contour;
        int n_nodes = rest.x.size();
        node_shares.push_back(residual_shares(rest));
        VectorXd couple = couple_shares(rest);
        auto in_chords = [&](int point) {
            return placed.in_chords(k, placed.seen(system.points[point].pos));
        };
        auto [near, far_share] = place_among_struts(mesh, k);

        std::map<int, int> pair_of; // by point
        auto &of_nodes = taken_by.emplace_back(n_nodes);
        for (auto [rib, share] : {std::pair(near, 1 - far_share),
                                  std::pair(near + 1, far_share)}) {
            if (share <= 0) continue;
            for (int node = 0; node < n_nodes; node++) {
                auto distance = [&](int point) {
                    return std::fabs(in_chords(point).x() - rest.x[node]);
                };
                int loaded = *std::ranges::min_element(ribs[rib], {}, distance);
                Vector3d at = placed.middle(k, 0)
                              + placed.chord[k] * (rest.x[node] * placed.chordwise.col(k)
                                                   + rest.y[node] * placed.normal.col(k));
                double apart = (at - placed.seen(system.points[loaded].pos)).norm();
                if (share >= 0.5 && apart > FRAME_TOLERANCE * placed.chord[k])
                    throw std::invalid_argument(
                        "the surface of panel " + std::to_string(k + 1)
                        + " is far from the point " + system.points[loaded].name
                        + " it loads: the mesh does not lie on the structure");
                auto [found, is_new] = pair_of.emplace(loaded, panel.size());
                if (is_new) {
                    panel.push_back(k), point.push_back(loaded);
                    residual_share.push_back(0), couple_share.push_back(0);
                }
                residual_share[found->second] += share * node_shares[k][node];
                couple_share[found->second] += share * couple[node];
                of_nodes[node].emplace_back(found->second, share);
            }
        }
    }
}

Vector3d SurfaceMap::load(int k, const SurfaceState &surface, Matrix2Xd &traction) const {
    const Contour &contour = surface.contour;
    Matrix2Xd forces = tractions(surface);
    for (int node = 0; node < contour.x.size(); node++)
        for (auto [pair, share] : taken_by[k][node])
            traction.col(pair) += share * forces.col(node);
    return {contour.y.dot(forces.row(0)) - contour.x.dot(forces.row(1)),
            node_shares[k].dot(contour.x), node_shares[k].dot(contour.y)};
}

SurfaceTables::SurfaceTables(const SurfaceMap &map) {
    const VectorXd &alpha = map.sections[0].alpha, &delta = map.sections[0].delta;
    std::vector<double> grid(alpha.begin(), alpha.end()), deflections(delta.begin(), delta.end());
    if (deflections.size() == 1) deflections.push_back(deflections[0] + 1);
    long n_states = grid.size() * deflections.size();
    int n_panels = map.sections.size(), n_pairs = map.panel.size();
    traction = {grid, std::vector(2, MatrixXd(n_pairs, n_states)), deflections};
    pattern = {grid, std::vector(3, MatrixXd(n_panels, n_states)), deflections};
    for (long state = 0; state < n_states; state++) {
        Matrix2Xd forces = Matrix2Xd::Zero(2, n_pairs);
        for (int k = 0; k < n_panels; k++) {
            Vector3d of_panel = map.load(k, map.sections[k].at(grid[state % grid.size()],
                                                               deflections[state / grid.size()]),
                                         forces);
            for (int which : {0, 1, 2}) pattern.values[which](k, state) = of_panel[which];
        }
        for (int which : {0, 1}) traction.values[which].col(state) = forces.row(which);
    }
}

} // namespace symawe
