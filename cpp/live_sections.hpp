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
    /// columns of the wing's panels, or pairs, in each of its parameters `p.live_*`.
    std::vector<std::pair<std::string, MatrixXd>> parameters(const VectorXd &alpha) const;

private:
    std::vector<VectorXd> offsets_of(const PanelRow &row, const Eigen::Matrix3Xd &pos_b,
                                     std::vector<VectorXd> *fractions = nullptr) const;

    std::shared_ptr<const SurfaceMap> map;
    std::vector<std::vector<int>> ribs;
    std::vector<StrutPlace> places; ///< of the panels
    Indices panel_of;               ///< the nearest to each rib
    std::vector<VectorXd> rest_offsets; ///< of each rib's points above its chord, in chords
    std::vector<Contour> rest;          ///< of the panels
    LivePolars polars;
    VectorXd reynolds, reference; ///< of the panels, the latter the angles last sampled about
    SampledPolars sampled;
};

} // namespace symawe
