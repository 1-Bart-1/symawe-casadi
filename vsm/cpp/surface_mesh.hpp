/// The surface of a wing as a mesh, from an .obj file: its slices along the span and how its
/// mass is spread.
#pragma once

#include <Eigen/Core>
#include <optional>
#include <string>
#include <vector>

#include "airfoil/kulfan.hpp"

namespace vsm {

using Eigen::Matrix3d;
using Eigen::Matrix3Xd;
using Eigen::Vector3d;

/// Triangles between vertices [m]. To be sliced, it has x from the leading to the trailing edge,
/// y along the span and z up.
struct SurfaceMesh {
    Matrix3Xd vertices;
    Eigen::Matrix3Xi faces; ///< the vertices of each triangle
};

/// The mesh of an .obj file. Refuses a face of more than three corners.
SurfaceMesh read_obj(const std::string &path);

/// Where the mass of a body is, for each kilogram.
struct UnitMass {
    Vector3d centre;  ///< [m]
    Matrix3d inertia; ///< [m^2] about the centre
};

/// Of a mass spread evenly over the area of `mesh`.
UnitMass unit_mass_of(const SurfaceMesh &mesh);

/// The edges of a wing at stations along its span.
struct MarchedEdges {
    Matrix3Xd le, te;  ///< [m]
    Matrix3Xd point;   ///< in the plane of each cut [m]
    Matrix3Xd tangent; ///< of the leading edge
    int size() const { return le.cols(); }
};

/// March the leading edge of `mesh` from the middle of the span to both tips in steps of the arc
/// length `step` [m]; ordered along y.
MarchedEdges march_edges(const SurfaceMesh &mesh, double step);

/// The marched stations nearest to `n` that are spread evenly along the quarter-chord line, seen
/// along the chord. Those with a chord below `least_chord` of the longest are left out, and the
/// outermost lie `wingtip_distance` [m] further inboard.
std::vector<int> spread_stations(const MarchedEdges &edges, int n, double wingtip_distance = 0,
                                 double least_chord = 0.01);

/// A slice of a wing.
struct MeshSection {
    Vector3d le, te;   ///< [m]
    Vector3d spanwise; ///< normal of the slice
    Matrix3Xd outline; ///< of the slice [m]
    Contour contour;   ///< over the chord, in Selig order
};

/// The axes [chordwise spanwise up] of the slice through a chord across a leading edge along
/// `tangent`; none where that runs along x.
std::optional<Matrix3d> slice_axes(const Vector3d &le, const Vector3d &te,
                                   const Vector3d &tangent);

/// The slice of `mesh` at one of its stations; none where it closes to no airfoil.
std::optional<MeshSection> slice_at(const SurfaceMesh &mesh, const Vector3d &le,
                                    const Vector3d &te, const Vector3d &point,
                                    const Vector3d &tangent);

/// `n` slices spread along the span of `mesh`, whose leading edge is marched in `n_bins` steps.
std::vector<MeshSection> sections_along(const SurfaceMesh &mesh, int n, int n_bins = 60,
                                        double wingtip_distance = 0);

} // namespace vsm
