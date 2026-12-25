#include "live_polars.hpp"

#include <algorithm>
#include <numbers>
#include <stdexcept>
#include <string>

#include "surface_pressure.hpp"

namespace vsm {

LivePolars::LivePolars(std::shared_ptr<const NeuralFoil> network,
                       std::vector<KulfanParameters> base, VectorXd offsets, double n_crit,
                       int n_stations, double xtr_upper, double xtr_lower)
    : network(std::move(network)), basis(n_stations, NeuralFoil::N_WEIGHTS),
      base(std::move(base)), offsets(std::move(offsets)), n_crit(n_crit), xtr_upper(xtr_upper),
      xtr_lower(xtr_lower), deformed(this->base),
      alpha_ref(VectorXd::Zero(this->base.size())) {
    if (this->base.empty()) throw std::invalid_argument("live polars without a panel");
    for (const KulfanParameters &airfoil : this->base)
        if (airfoil.upper_weights.size() != NeuralFoil::N_WEIGHTS ||
            airfoil.lower_weights.size() != NeuralFoil::N_WEIGHTS)
            throw std::invalid_argument("live polars take airfoils of " +
                                        std::to_string(NeuralFoil::N_WEIGHTS) +
                                        " weights per surface");
    int last = this->offsets.size() - 1;
    if (last < 1 || !std::ranges::is_sorted(this->offsets, std::ranges::less_equal{}) ||
        this->offsets(0) >= 0 || this->offsets(last) <= 0)
        throw std::invalid_argument("the sample offsets of live polars have to ascend from below "
                                    "to above zero");
}

VectorXd LivePolars::default_offsets() {
    return VectorXd::LinSpaced(9, -12, 12) * std::numbers::pi / 180;
}

void LivePolars::check_panels(int given, const char *what) const {
    if (given != n_panels())
        throw std::invalid_argument(std::to_string(given) + " " + what + " for " +
                                    std::to_string(n_panels()) + " panels");
}

void LivePolars::deform(const MatrixXd &deflection) {
    check_panels(deflection.cols(), "deflections");
    for (int panel = 0; panel < n_panels(); panel++)
        deformed[panel] =
            basis.deform(base[panel], deflection.col(panel), deflection.col(panel));
}

SampledPolars LivePolars::sample(const VectorXd &alpha_ref, const VectorXd &reynolds) {
    check_panels(alpha_ref.size(), "reference angles");
    check_panels(reynolds.size(), "Reynolds numbers");
    int n_samples = offsets.size();
    SampledPolars polars;
    polars.alpha = offsets.replicate(1, n_panels()).rowwise() + alpha_ref.transpose();
    MatrixXf inputs(NeuralFoil::N_INPUTS, polars.alpha.size());
    for (int panel = 0; panel < n_panels(); panel++)
        for (int k = 0; k < n_samples; k++)
            inputs.col(panel * n_samples + k) = NeuralFoil::input_of(
                deformed[panel],
                {polars.alpha(k, panel), reynolds(panel), n_crit, xtr_upper, xtr_lower});

    AirfoilCoefficients sampled = network->evaluate(inputs).coefficients();
    auto by_panel = [&](const VectorXd &values) {
        return values.reshaped(n_samples, n_panels());
    };
    polars.cl = by_panel(sampled.cl);
    polars.cd = by_panel(sampled.cd);
    polars.cm = by_panel(sampled.cm);
    polars.confidence = by_panel(sampled.confidence).colwise().minCoeff();
    this->alpha_ref = alpha_ref;
    return polars;
}

double LivePolars::drift(const VectorXd &alpha) const {
    check_panels(alpha.size(), "angles of attack");
    double reach = std::min(-offsets(0), offsets(offsets.size() - 1));
    return (alpha - alpha_ref).cwiseAbs().maxCoeff() / reach;
}

std::vector<VectorXd> LivePolars::pressure(const std::vector<Contour> &contours,
                                           const VectorXd &alpha,
                                           const VectorXd &reynolds) const {
    check_panels(contours.size(), "contours");
    check_panels(alpha.size(), "angles of attack");
    check_panels(reynolds.size(), "Reynolds numbers");
    MatrixXf inputs(NeuralFoil::N_INPUTS, n_panels());
    for (int panel = 0; panel < n_panels(); panel++)
        inputs.col(panel) = NeuralFoil::input_of(
            deformed[panel], {alpha(panel), reynolds(panel), n_crit, xtr_upper, xtr_lower});
    NeuralFoilOutput output = network->evaluate(inputs);
    MatrixXd upper = output.edge_velocity(Side::UPPER), lower = output.edge_velocity(Side::LOWER);
    std::vector<VectorXd> pressure;
    for (int panel = 0; panel < n_panels(); panel++)
        pressure.push_back(contour_pressure(contours[panel], network->stations, upper.col(panel),
                                            lower.col(panel)));
    return pressure;
}

VectorXd LivePolars::shape_offset(int panel, const VectorXd &x) const {
    return shape_matrix(x, NeuralFoil::N_WEIGHTS) *
           (deformed.at(panel).upper_weights - base[panel].upper_weights);
}

} // namespace vsm
