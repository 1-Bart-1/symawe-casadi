/// What follows from where the panels of a wing of points are as it is placed: the flap each
/// belongs to, and how the pressure on them loads the points of the wing's ribs.
#pragma once

#include "network.hpp"
#include "system.hpp"

namespace symawe {

using namespace vsm;

/// A row of panels between the edges [m] of its sections, in the wing's frame.
struct PanelRow {
    PanelRow() = default;
    PanelRow(Eigen::Matrix3Xd le, Eigen::Matrix3Xd te, const std::vector<double> &chord_weight);

    /// Between the edges of panel `k`, `share` of the way along its chord.
    Vector3d middle(int k, double share) const;
    /// How far `pos` lies behind and above the leading edge of panel `k`, in chords.
    Vector2d in_chords(int k, const Vector3d &pos) const;

    Eigen::Matrix3Xd le, te;            ///< of the sections [m]
    Eigen::Matrix3Xd chordwise, normal; ///< of the panels
    std::vector<double> chord;          ///< [m]
};

/// The panels of the wing as it is placed, in its frame at the world's origin.
struct PlacedPanels : PanelRow {
    explicit PlacedPanels(const KiteSystem &system);

    /// A vector of the world in the wing's frame.
    Vector3d seen(const Vector3d &vector) const { return axes.transpose() * vector; }
    /// The panels' area [m^2] seen along the frame's z.
    double projected_area() const;

    Eigen::Matrix3d axes;
};

/// Where a panel lies among the struts: behind which, and how far on to the next.
struct StrutPlace {
    int near;
    double far_share;
};
StrutPlace place_among_struts(const AeroMesh &mesh, int panel);

/// The points along the chord of every strut of the wing's mesh: those of the station that has
/// both its edges, one where several are placed alike, or else the two edges.
std::vector<std::vector<int>> ribs_of(const KiteSystem &system);

/// The flap nearest to each panel along the span.
std::vector<int> nearest_flaps(const KiteSystem &system, const PlacedPanels &placed);

/// How the surface of every panel loads the points of the ribs it lies between.
///
/// A node of a panel's contour loads the point nearest along the chord on each of the two ribs,
/// by how near the rib is. What the points take of a panel is its pressure and friction, a
/// `residual_share` of what these lack to the panel's force, which adds up to 1, and a
/// `couple_share` of a force along its normal, which adds up to 0 and to a moment of -1 chord.
struct SurfaceMap {
    SurfaceMap(const KiteSystem &system, const PlacedPanels &placed);

    /// Add to `traction`, a column per pair, the force of the pressure and friction on the
    /// `surface` of the panel `k`, chordwise and normal, over the dynamic pressure on its area.
    /// Returns their moment about its leading edge over that and the chord, and how far behind
    /// and above that edge the residual acts, in chords.
    Vector3d load(int k, const SurfaceState &surface, Eigen::Matrix2Xd &traction) const;

    Indices panel, point; ///< of each pair of them
    std::vector<double> residual_share, couple_share;
    std::vector<SectionAero> sections; ///< of the panels

private:
    std::vector<VectorXd> node_shares; ///< of each panel's residual
    /// for each node of each panel the pairs it loads and its shares in them
    std::vector<std::vector<std::vector<std::pair<int, double>>>> taken_by;
};

/// What `SurfaceMap::load` gives of the tabulated surfaces over the angle of attack and the
/// deflection: the traction of the pairs, and of the panels what it returns.
struct SurfaceTables {
    explicit SurfaceTables(const SurfaceMap &map);
    Tables traction, pattern;
};

} // namespace symawe
