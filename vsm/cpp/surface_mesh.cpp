#include "surface_mesh.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <deque>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <tuple>

#include "errors.hpp"
#include "vortex_step_method.h"

namespace vsm {
namespace {

using Piece = std::pair<Vector3d, Vector3d>;

constexpr int MAX_STEPS = 10'000;       ///< of a march to one tip
constexpr double SAME_POINT = 1e-6;     ///< [m]
constexpr double JOINED = 1e-4;         ///< [m] between the ends of pieces that meet
constexpr double DENSE = 0.005;         ///< longest edge of an outline over its chord
constexpr int MAX_PIECES = 100;         ///< an edge of an outline is split into

/// Where the plane through `point` with the unit `normal` cuts the triangles of `mesh`.
std::vector<Piece> cut(const SurfaceMesh &mesh, const Vector3d &point, const Vector3d &normal) {
    Eigen::RowVectorXd height = normal.transpose() * (mesh.vertices.colwise() - point);
    std::vector<Piece> pieces;
    for (const auto &face : mesh.faces.colwise()) {
        std::vector<Vector3d> ends;
        auto add = [&](const Vector3d &end) {
            auto is_end = [&](const Vector3d &other) { return (end - other).norm() < SAME_POINT; };
            if (std::ranges::none_of(ends, is_end)) ends.push_back(end);
        };
        for (int k = 0; k < 3; k++) {
            int from = face[k], to = face[(k + 1) % 3];
            Vector3d start = mesh.vertices.col(from);
            if (height[from] * height[to] < 0)
                add(start + height[from] / (height[from] - height[to])
                                * (mesh.vertices.col(to) - start));
            else if (std::fabs(height[from]) < SAME_POINT)
                add(start);
        }
        if (ends.size() == 2) pieces.emplace_back(ends[0], ends[1]);
    }
    return pieces;
}

/// The foremost and the rearmost point of the vertical cut at `y`, none beside the mesh.
std::optional<Piece> edges_at(const SurfaceMesh &mesh, double y) {
    std::vector<Piece> pieces = cut(mesh, {0, y, 0}, Vector3d::UnitY());
    if (pieces.empty()) return {};
    Piece found = {pieces[0].first, pieces[0].first};
    for (const Piece &piece : pieces)
        for (const Vector3d &end : {piece.first, piece.second}) {
            if (end.x() < found.first.x()) found.first = end;
            if (end.x() > found.second.x()) found.second = end;
        }
    return found;
}

struct Station {
    Vector3d le, te, point;
};

/// The outermost station within a `step` along `tangent` from the leading edge `before` that is
/// still an airfoil, whose leading edge lies less than the step further along the chord.
std::optional<Station> tip_station(const SurfaceMesh &mesh, const Vector3d &before,
                                   const Vector3d &tangent, double step) {
    constexpr int N_HALVINGS = 24;
    double inner = 0, outer = step;
    std::optional<Station> tip;
    for (int k = 0; k < N_HALVINGS; k++) {
        double middle = (inner + outer) / 2;
        Vector3d point = before + middle * tangent;
        std::optional<Piece> edges = edges_at(mesh, point.y());
        if (edges && std::fabs(edges->first.x() - before.x()) < step
            && slice_at(mesh, edges->first, edges->second, point, tangent)) {
            inner = middle;
            tip = {edges->first, edges->second, point};
        } else {
            outer = middle;
        }
    }
    return tip;
}

/// Stations from the leading edge `start` to the tip on the side `direction` of y.
std::vector<Station> march(const SurfaceMesh &mesh, const Vector3d &start, double step,
                           double direction) {
    std::vector<Station> stations;
    Vector3d before = start, tangent(0, direction, 0);
    for (int k = 0; k < MAX_STEPS; k++) {
        Vector3d point = before + step * tangent;
        std::optional<Piece> edges = edges_at(mesh, point.y());
        if (!edges) {
            if (auto tip = tip_station(mesh, before, tangent, step)) stations.push_back(*tip);
            break;
        }
        Vector3d along = edges->first - before;
        if (along.norm() < 1e-9 || along.y() * direction <= 0) break;
        stations.push_back({edges->first, edges->second, point});
        tangent = along.normalized();
        before = edges->first;
    }
    return stations;
}

/// The `pieces` joined end to end; those that meet none follow on.
std::deque<Vector3d> joined(const std::vector<Piece> &pieces) {
    std::deque<Vector3d> line = {pieces[0].first, pieces[0].second};
    std::vector<Piece> left(pieces.begin() + 1, pieces.end());
    auto meet = [](const Vector3d &one, const Vector3d &other) {
        return (one - other).norm() < JOINED;
    };
    /// how a piece goes on: forward or backward at the back of the line, or at its front
    auto way = [&](const Piece &piece) {
        if (meet(piece.first, line.back())) return 1;
        if (meet(piece.second, line.back())) return 2;
        if (meet(piece.first, line.front())) return 3;
        return meet(piece.second, line.front()) ? 4 : 0;
    };
    while (!left.empty()) {
        auto next = std::ranges::find_if(left, [&](const Piece &piece) { return way(piece) > 0; });
        if (next == left.end()) next = left.begin();
        switch (auto [first, second] = *next; way(*next)) {
            case 1: line.push_back(second); break;
            case 2: line.push_back(first); break;
            case 3: line.push_front(second); break;
            case 4: line.push_front(first); break;
            default: line.push_back(first), line.push_back(second);
        }
        left.erase(next);
    }
    return line;
}

/// The points of `line` with further ones between those more than `longest` apart.
Matrix3Xd dense(const std::deque<Vector3d> &line, double longest) {
    std::vector<Vector3d> points;
    for (size_t k = 0; k + 1 < line.size(); k++) {
        Vector3d along = line[k + 1] - line[k];
        int n = std::clamp<int>(std::ceil(along.norm() / longest), 1, MAX_PIECES);
        for (int piece = 0; piece < n; piece++)
            points.push_back(line[k] + along * (double(piece) / n));
    }
    points.push_back(line.back());
    Matrix3Xd found(3, points.size());
    for (size_t k = 0; k < points.size(); k++) found.col(k) = points[k];
    return found;
}

/// The nodes of a slice, in any order, sorted from the trailing edge over the upper surface to
/// the leading edge and back.
Contour in_selig_order(const Contour &contour) {
    int n = contour.size(), le = contour.leading_edge();
    auto is_upper = [&](int k) { return contour.y[k] >= contour.y[le]; };
    std::vector<int> upper, lower;
    for (int k = 0; k < n; k++) (is_upper(k) ? upper : lower).push_back(k);
    if (std::min(upper.size(), lower.size()) < n / 4.0) {
        std::vector<int> ahead(le + 1), behind(n - le);
        std::iota(ahead.begin(), ahead.end(), 0);
        std::iota(behind.begin(), behind.end(), le);
        bool above = contour.y.head(le + 1).mean() > contour.y.tail(n - le).mean();
        std::tie(upper, lower) = above ? std::tie(ahead, behind) : std::tie(behind, ahead);
    }
    auto x_of = [&](int k) { return contour.x[k]; };
    std::ranges::stable_sort(upper, std::ranges::greater(), x_of);
    std::ranges::stable_sort(lower, {}, x_of);
    if (!upper.empty() && !lower.empty()) {
        int last = upper.back(), first = lower.front();
        if (std::fabs(contour.x[last] - contour.x[first]) < SAME_POINT
            && std::fabs(contour.y[last] - contour.y[first]) < SAME_POINT)
            lower.erase(lower.begin());
    }
    upper.insert(upper.end(), lower.begin(), lower.end());
    return {contour.x(upper), contour.y(upper)};
}

} // namespace

SurfaceMesh read_obj(const std::string &path) {
    std::ifstream file(path);
    if (!file) throw std::invalid_argument("cannot open " + path);
    std::vector<double> vertices;
    std::vector<int> faces;
    std::string line;
    auto refuse = [&](const std::string &problem) {
        throw std::invalid_argument(path + ": " + problem + ": " + line);
    };
    while (std::getline(file, line)) {
        std::istringstream fields(line);
        std::string kind;
        fields >> kind;
        if (kind == "v") {
            double x, y, z;
            if (!(fields >> x >> y >> z)) refuse("a vertex without three numbers");
            vertices.insert(vertices.end(), {x, y, z});
        } else if (kind == "f") {
            int n_corners = 0;
            for (std::string corner; fields >> corner; n_corners++) {
                int vertex = std::atoi(corner.c_str()), n = vertices.size() / 3;
                if (vertex < 0) vertex += n + 1; // counted from the last one
                if (vertex < 1) refuse("a face without vertices");
                faces.push_back(vertex - 1);
            }
            if (n_corners != 3) refuse("a face that is no triangle; triangulate the mesh first");
        }
    }
    int n_vertices = vertices.size() / 3;
    if (faces.empty() || std::ranges::max(faces) >= n_vertices)
        throw std::invalid_argument(path + ": the faces do not fit the vertices");
    return {Eigen::Map<Matrix3Xd>(vertices.data(), 3, n_vertices),
            Eigen::Map<Eigen::Matrix3Xi>(faces.data(), 3, faces.size() / 3)};
}

UnitMass unit_mass_of(const SurfaceMesh &mesh) {
    auto corners = [&](int face) -> Matrix3d {
        return mesh.vertices(Eigen::all, mesh.faces.col(face));
    };
    int n = mesh.faces.cols();
    Eigen::VectorXd area(n);
    Vector3d centre = Vector3d::Zero();
    for (int face = 0; face < n; face++) {
        Matrix3d at = corners(face);
        area[face] = (at.col(1) - at.col(0)).cross(at.col(2) - at.col(0)).norm() / 2;
        centre += area[face] * at.rowwise().mean();
    }
    centre /= area.sum();
    Matrix3d second = Matrix3d::Zero(); // moment of the area
    for (int face = 0; face < n; face++) {
        Matrix3d at = corners(face).colwise() - centre;
        Vector3d sum = at.rowwise().sum();
        second += area[face] / 12 * (at * at.transpose() + sum * sum.transpose());
    }
    return {centre, (second.trace() * Matrix3d::Identity() - second) / area.sum()};
}

MarchedEdges march_edges(const SurfaceMesh &mesh, double step) {
    double middle = (mesh.vertices.row(1).minCoeff() + mesh.vertices.row(1).maxCoeff()) / 2;
    std::optional<Piece> edges = edges_at(mesh, middle);
    if (!edges) throw std::invalid_argument("the middle of the span cuts nothing of the mesh");
    std::vector<Station> stations = march(mesh, edges->first, step, -1);
    std::ranges::reverse(stations);
    stations.push_back({edges->first, edges->second, {0, middle, 0}});
    for (const Station &station : march(mesh, edges->first, step, 1)) stations.push_back(station);
    int n = stations.size();
    if (n < 3) throw std::invalid_argument("the mesh has no span to march along y");
    MarchedEdges found{Matrix3Xd(3, n), Matrix3Xd(3, n), Matrix3Xd(3, n), Matrix3Xd(3, n)};
    for (int k = 0; k < n; k++) {
        found.le.col(k) = stations[k].le, found.te.col(k) = stations[k].te;
        found.point.col(k) = stations[k].point;
    }
    for (int k = 0; k < n; k++) {
        int inner = std::clamp(k, 1, n - 2);
        found.tangent.col(k) = (found.le.col(inner + 1) - found.le.col(inner - 1)).normalized();
    }
    return found;
}

std::vector<int> spread_stations(const MarchedEdges &edges, int n, double wingtip_distance,
                                 double least_chord) {
    Eigen::RowVectorXd chord = (edges.te - edges.le).colwise().norm();
    std::vector<int> usable;
    for (int k = 0; k < edges.size(); k++)
        if (chord[k] >= least_chord * chord.maxCoeff()) usable.push_back(k);
    Matrix3Xd quarter = 0.75 * edges.le + 0.25 * edges.te;
    Eigen::VectorXd along = Eigen::VectorXd::Zero(edges.size());
    for (int k = 1; k < edges.size(); k++)
        along[k] = along[k - 1] + (quarter.col(k) - quarter.col(k - 1)).tail<2>().norm();
    double first = along[usable.front()], last = along[usable.back()];
    double inset = std::clamp(wingtip_distance, 0.0, (last - first) / 2);
    std::vector<int> found;
    for (int k = 0; k < n; k++) {
        double wanted = n == 1 ? (first + last) / 2
                               : first + inset + (last - first - 2 * inset) * k / (n - 1);
        int nearest;
        (along.array() - wanted).abs().minCoeff(&nearest);
        found.push_back(nearest);
    }
    return found;
}

std::optional<Matrix3d> slice_axes(const Vector3d &le, const Vector3d &te,
                                   const Vector3d &tangent) {
    Vector3d up = Vector3d::UnitX().cross(tangent);
    if (up.norm() < 1e-9) return {};
    up.normalize();
    if (up.z() < 0) up = -up;
    Vector3d spanwise = up.cross(Vector3d::UnitX()).normalized();
    Vector3d chordwise = spanwise.cross(up).normalized();
    if (chordwise.dot(te - le) < 0) chordwise = -chordwise;
    return Matrix3d{{chordwise.x(), spanwise.x(), up.x()},
                    {chordwise.y(), spanwise.y(), up.y()},
                    {chordwise.z(), spanwise.z(), up.z()}};
}

std::optional<MeshSection> slice_at(const SurfaceMesh &mesh, const Vector3d &le,
                                    const Vector3d &te, const Vector3d &point,
                                    const Vector3d &tangent) {
    std::optional<Matrix3d> axes = slice_axes(le, te, tangent);
    if (!axes) return {};
    std::vector<Piece> pieces = cut(mesh, point, axes->col(1));
    if (pieces.empty()) return {};
    std::deque<Vector3d> line = joined(pieces);
    if (line.size() < 5) return {};
    MeshSection section{le, te, axes->col(1), dense(line, DENSE * (te - le).norm()), {}};
    Matrix3Xd seen = axes->transpose() * (section.outline.colwise() - le);
    if (seen.row(0).maxCoeff() - seen.row(0).minCoeff() < 1e-10) return {};
    section.contour = in_selig_order(normalized({seen.row(0), seen.row(2)}));
    return section;
}

std::vector<MeshSection> sections_along(const SurfaceMesh &mesh, int n, int n_bins,
                                        double wingtip_distance) {
    double span = mesh.vertices.row(1).maxCoeff() - mesh.vertices.row(1).minCoeff();
    MarchedEdges edges = march_edges(mesh, span / n_bins);
    std::vector<MeshSection> sections;
    for (int k : spread_stations(edges, n, wingtip_distance))
        if (auto section = slice_at(mesh, edges.le.col(k), edges.te.col(k), edges.point.col(k),
                                    edges.tangent.col(k)))
            sections.push_back(*section);
    if (sections.empty()) throw std::invalid_argument("no slice of the mesh is an airfoil");
    return sections;
}

} // namespace vsm

using namespace vsm;
using Row = Eigen::Map<const Matrix3Xd>;

static SurfaceMesh mesh_of(const vsm_surface_mesh &mesh) {
    return {Row(mesh.vertices, 3, mesh.n_vertices),
            Eigen::Map<const Eigen::Matrix3Xi>(mesh.faces, 3, mesh.n_faces)};
}

int vsm_march_edges(const vsm_surface_mesh *mesh, double step, int capacity, int *count,
                    double *le, double *te, double *point, double *tangent) {
    return guarded([&] {
        MarchedEdges edges = march_edges(mesh_of(*mesh), step);
        *count = edges.size();
        if (*count > capacity)
            throw std::invalid_argument("the march took " + std::to_string(*count) + " stations");
        for (auto [out, columns] : {std::pair(le, &edges.le), std::pair(te, &edges.te),
                                    std::pair(point, &edges.point),
                                    std::pair(tangent, &edges.tangent)})
            std::copy_n(columns->data(), columns->size(), out);
    });
}

int vsm_spread_stations(int n_stations, const double *le, const double *te, int n,
                        double wingtip_distance, double least_chord, int *stations) {
    return guarded([&] {
        MarchedEdges edges{.le = Row(le, 3, n_stations), .te = Row(te, 3, n_stations)};
        std::ranges::copy(spread_stations(edges, n, wingtip_distance, least_chord), stations);
    });
}

int vsm_slice_axes(const double *le, const double *te, const double *tangent, double *axes) {
    return guarded([&] {
        Eigen::Map<Matrix3d>(axes, 3, 3) =
            slice_axes(Vector3d(le), Vector3d(te), Vector3d(tangent)).value_or(Matrix3d::Zero());
    });
}

int vsm_slice(const vsm_surface_mesh *mesh, const double *le, const double *te,
              const double *point, const double *tangent, int capacity, int *n_outline,
              double *outline, int *n_contour, double *x, double *y) {
    return guarded([&] {
        MeshSection section = slice_at(mesh_of(*mesh), Vector3d(le), Vector3d(te),
                                       Vector3d(point), Vector3d(tangent))
                                  .value_or(MeshSection());
        *n_outline = section.outline.cols(), *n_contour = section.contour.x.size();
        if (std::max(*n_outline, *n_contour) > capacity) return;
        std::copy_n(section.outline.data(), section.outline.size(), outline);
        std::copy_n(section.contour.x.data(), *n_contour, x);
        std::copy_n(section.contour.y.data(), *n_contour, y);
    });
}
