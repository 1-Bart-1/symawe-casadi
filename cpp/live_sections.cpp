#include "live_sections.hpp"

#include <algorithm>
#include <cmath>
#include <ranges>
#include <stdexcept>

#include "airfoil/surface_pressure.hpp"

namespace symawe {
namespace {

constexpr double VISCOSITY = 1.81e-5; ///< [kg/(m s)] of the air

std::vector<Contour> contours_of(const std::vector<SectionAero> &sections) {
    std::vector<Contour> contours;
    for (const SectionAero &section : sections) contours.push_back(section.at(0, 0).contour);
    return contours;
}

std::vector<KulfanParameters> fitted(const std::vector<Contour> &contours) {
    std::vector<KulfanParameters> airfoils;
    for (const Contour &contour : contours)
        airfoils.push_back(fit_kulfan(shrink_wrap(contour), NeuralFoil::N_WEIGHTS).parameters);
    return airfoils;
}

/// `values`, a row per number, as the cells that a `Lookup` over two variables gives where its
/// tables hold them everywhere.
MatrixXd constant_cells(const MatrixXd &values) {
    MatrixXd cells = MatrixXd::Zero(4 * values.rows(), values.cols());
    for (int row = 0; row < values.rows(); row++) cells.row(4 * row) = values.row(row);
    return cells;
}

} // namespace

Eigen::RowVector3d LivePanel::coefficients(double alpha) const {
    int last = sampled.size() - 1;
    if (alpha <= sampled[0]) return polar.row(0);
    if (alpha >= sampled[last]) return polar.row(last);
    int above = std::ranges::upper_bound(sampled, alpha) - sampled.begin();
    double share = (alpha - sampled[above - 1]) / (sampled[above] - sampled[above - 1]);
    return (1 - share) * polar.row(above - 1) + share * polar.row(above);
}

void use_live_polars(KiteSystem &system, const std::string &directory,
                     const std::string &model_size) {
    auto is_pressed = [](const Wing &wing) {
        return wing.panels() && wing.aero_mode == AeroMode::PRESSURE;
    };
    if (std::ranges::none_of(system.wings, is_pressed))
        throw std::invalid_argument(
            "live polars need a wing that flies by the pressure on its surface");
    auto network = std::make_shared<NeuralFoil>(directory, model_size);
    for (Wing &wing : system.wings | std::views::filter(is_pressed)) {
        AeroMesh &mesh = *wing.mesh;
        mesh.network = network;
        mesh.alpha_grid.clear(), mesh.deflections.clear();
        mesh.cl = mesh.cd = mesh.cm = MatrixXd(mesh.n_panels(), 0);
    }
}

LiveSections::LiveSections(const KiteSystem &system, int wing)
    : map(std::make_shared<SurfaceMap>(system, wing, PlacedPanels(system, wing))),
      ribs(ribs_of(system, wing)), rest(contours_of(map->sections)),
      flow(system.wings[wing].mesh->live),
      polars(system.wings[wing].mesh->network, fitted(rest), flow.offsets, flow.n_crit, 60,
             flow.xtr_upper, flow.xtr_lower) {
    const AeroMesh &mesh = *system.wings[wing].mesh;
    for (int k = 0; k < mesh.n_panels(); k++) places.push_back(place_among_struts(mesh, k));
    for (int rib = 0; rib < int(ribs.size()); rib++) {
        auto distance = [&](const StrutPlace &place) {
            return std::fabs(place.near + place.far_share - rib);
        };
        panel_of.push_back(std::ranges::min_element(places, {}, distance) - places.begin());
    }
    PlacedPanels placed(system, wing);
    Eigen::Matrix3Xd pos_b(3, system.points.size());
    for (size_t k = 0; k < system.points.size(); k++)
        pos_b.col(k) = placed.seen(system.points[k].pos);
    rest_offsets = offsets_of(placed, pos_b);
}

/// How far the points of each rib lie above its chord, and how far behind its leading edge, in
/// chords.
std::vector<VectorXd> LiveSections::offsets_of(const PanelRow &row, const Eigen::Matrix3Xd &pos_b,
                                               std::vector<VectorXd> *fractions) const {
    std::vector<VectorXd> offsets;
    for (size_t rib = 0; rib < ribs.size(); rib++) {
        VectorXd behind(ribs[rib].size()), above = behind;
        for (size_t k = 0; k < ribs[rib].size(); k++) {
            Vector2d at = row.in_chords(panel_of[rib], pos_b.col(ribs[rib][k]));
            behind[k] = at.x(), above[k] = at.y();
        }
        offsets.push_back(above);
        if (fractions) fractions->push_back(behind);
    }
    return offsets;
}

void LiveSections::bend(const PanelRow &row, const Eigen::Matrix3Xd &pos_b,
                        const Eigen::Matrix3Xd &inflow, const Eigen::RowVectorXd &rho) {
    std::vector<VectorXd> fractions, offsets = offsets_of(row, pos_b, &fractions);
    const VectorXd &x = polars.basis.x;
    MatrixXd of_ribs(x.size(), ribs.size()), of_panels(x.size(), places.size());
    for (size_t rib = 0; rib < ribs.size(); rib++)
        of_ribs.col(rib) =
            resampled_deflection(fractions[rib], offsets[rib] - rest_offsets[rib], x);
    reynolds.resize(places.size());
    for (size_t k = 0; k < places.size(); k++) {
        auto [near, far_share] = places[k];
        of_panels.col(k) = (1 - far_share) * of_ribs.col(near);
        if (far_share > 0) of_panels.col(k) += far_share * of_ribs.col(near + 1);
        reynolds[k] = rho[k] * inflow.col(k).norm() * row.chord[k] / VISCOSITY;
    }
    polars.deform(of_panels);
}

SampledLift LiveSections::lift_about(const VectorXd &alpha) {
    reference = alpha;
    sampled = polars.sample(alpha, reynolds);
    return {sampled.alpha, sampled.cl};
}

std::vector<Contour> LiveSections::bent() const {
    std::vector<Contour> bent = rest;
    for (size_t k = 0; k < bent.size(); k++) bent[k].y += polars.shape_offset(k, rest[k].x);
    return bent;
}

LivePanel LiveSections::panel(int panel, const VectorXd &alpha) const {
    if (panel < 0) sampled.confidence.minCoeff(&panel);
    if (panel >= int(places.size()))
        throw std::out_of_range("the wing has no panel " + std::to_string(panel));
    Eigen::MatrixX3d polar(sampled.cl.rows(), 3);
    polar << sampled.cl.col(panel), sampled.cd.col(panel), sampled.cm.col(panel);
    return {panel, alpha[panel], reynolds[panel], sampled.confidence[panel], flow,
            bent()[panel], sampled.alpha.col(panel), polar};
}

std::vector<std::pair<std::string, MatrixXd>>
LiveSections::parameters(const VectorXd &alpha) const {
    int n_panels = places.size(), n_samples = sampled.cl.rows();
    MatrixXd samples(3 * AeroMesh::LiveSampling::MOST, n_panels);
    for (int k = 0; const MatrixXd *table : {&sampled.cl, &sampled.cd, &sampled.cm})
        for (int sample = 0; sample < AeroMesh::LiveSampling::MOST; sample++)
            samples.row(k++) = table->row(std::min(sample, n_samples - 1));
    std::vector<Contour> bent = this->bent();
    std::vector<VectorXd> pressure = polars.pressure(bent, alpha, reynolds);
    Eigen::Matrix2Xd traction = Eigen::Matrix2Xd::Zero(2, map->panel.size());
    Eigen::Matrix3Xd pattern(3, n_panels);
    for (int k = 0; k < n_panels; k++) {
        auto friction = [&](double fraction) { return flat_plate_friction(fraction, reynolds[k]); };
        pattern.col(k) =
            map->load(k, {bent[k], pressure[k], rest[k].x.unaryExpr(friction)}, traction);
    }
    return {{"p.live_alpha", reference.transpose()},
            {"p.live_polars", samples},
            {"p.live_confidence", sampled.confidence.transpose()},
            {"p.live_drift", MatrixXd::Constant(1, 1, polars.drift(alpha))},
            {"p.live_traction", constant_cells(traction)},
            {"p.live_pattern", constant_cells(pattern)}};
}

} // namespace symawe
