/// Sections of a wing whose polars and pressure follow the shape its points bend them to.
#pragma once

#include "airfoil/live_polars.hpp"
#include "panels.hpp"
#include "vortex_wing.hpp"

namespace symawe {

using namespace vsm;

/// Fly the wings of `system` that are of `AeroMode::PRESSURE` by polars that the network of
/// `model_size` in `directory` gives as they fly, in place of the tables of their meshes.
void use_live_polars(KiteSystem &system, const std::string &directory,
                     const std::string &model_size);

/// A panel of a wing on live polars as it flies: its section as it is bent, in chords, the flow
/// about it, how far the network trusts its polar, and the polar, a row of lift, drag and moment
/// coefficient for each of the angles `sampled` [rad].
struct LivePanel {
    int panel;
    double alpha; ///< [rad]
    double reynolds, confidence;
    AeroMesh::LiveSampling flow;
    Contour contour;
    VectorXd sampled;
    Eigen::MatrixX3d polar;

    /// The coefficients at `alpha` [rad] as the wing flies them: on the lines between the
    /// samples, and beyond these as at the last.
    Eigen::RowVector3d coefficients(double alpha) const;
};

/// The airfoils of a wing's panels, their camber bent as the points of its ribs move off the
/// line between the ribs' edges.
class LiveSections {
public:
    LiveSections(const KiteSystem &system, int wing);

    /// Bend the sections as all points stand at `pos_b` [m], the panels being `row`, in the
    /// inflow [m/s] and the air [kg/m^3] that each panel sees.
    void bend(const PanelRow &row, const Eigen::Matrix3Xd &pos_b, const Eigen::Matrix3Xd &inflow,
              const Eigen::RowVectorXd &rho);
    /// Sample the polars about the panels' angles of attack `alpha` [rad].
    SampledLift lift_about(const VectorXd &alpha);
    /// What a model takes of the polars last sampled and of the pressure at `alpha` [rad]: the
    /// columns of the wing's panels, or pairs, in each of its parameters `p.live_*`, of every
    /// polar `n_kept` samples with the last repeated.
    std::vector<std::pair<std::string, MatrixXd>> parameters(const VectorXd &alpha,
                                                             int n_kept) const;
    /// The `panel` as it was last bent and sampled, at its angle of `alpha` [rad]; with a
    /// `panel` of -1 the one whose polar the network trusts least.
    LivePanel panel(int panel, const VectorXd &alpha) const;

private:
    std::vector<Contour> bent() const;
    std::vector<VectorXd> offsets_of(const PanelRow &row, const Eigen::Matrix3Xd &pos_b,
                                     std::vector<VectorXd> *fractions = nullptr) const;

    std::shared_ptr<const SurfaceMap> map;
    std::vector<std::vector<int>> ribs;
    std::vector<StrutPlace> places; ///< of the panels
    Indices panel_of;               ///< the nearest to each rib
    std::vector<VectorXd> rest_offsets; ///< of each rib's points above its chord, in chords
    std::vector<Contour> rest;          ///< of the panels
    AeroMesh::LiveSampling flow;
    LivePolars polars;
    VectorXd reynolds, reference; ///< of the panels, the latter the angles last sampled about
    SampledPolars sampled;
};

} // namespace symawe
