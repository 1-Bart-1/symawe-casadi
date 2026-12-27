#include "tube_laws.hpp"

#include <cmath>
#include <stdexcept>

#include "bodies.h"
#include "network.hpp"

namespace symawe {

double tube_mass(double radius, double length, double areal_density) {
    if (radius < 0 || length < 0 || areal_density < 0)
        throw std::invalid_argument("a tube's radius, length and areal density are not negative");
    return 2 * M_PI * radius * length * areal_density;
}

using namespace vsm;
namespace {

constexpr double POISSON_RATIO = 0.3; ///< of the isotropic fabric
constexpr int N_SAMPLES = 120;        ///< of Breukels' curve up to its collapse
constexpr int N_SLACK = 240;          ///< of the angle over which the fabric is slack
constexpr double NEAR_LIMIT = 0.97;   ///< of the collapse moment, up to where the fit looks
constexpr double MIN_EXPONENT = 0.05, MAX_EXPONENT = 100;

MatrixXd number(double value) { return MatrixXd::Constant(1, 1, value); }

/// Rows of numbers of a kernel's outputs, by name.
class Evaluated {
public:
    Evaluated(const compiled_kernel &kernel, const std::vector<MatrixXd> &inputs)
        : kernel(kernel), outputs(evaluate(kernel, inputs)) {}
    Eigen::RowVectorXd operator[](const char *name) const {
        return outputs.row(output_rows(kernel, name).first);
    }

private:
    const compiled_kernel &kernel;
    MatrixXd outputs;
};

/// Breukels' fits of `tube`, positive where they hold.
Evaluated fits_of(const InflatedTube &tube) {
    if (!(tube.radius > 0) || !(tube.pressure > 0))
        throw std::invalid_argument("an inflated tube has a positive radius and pressure");
    if (tube.constants.size() != 19)
        throw std::invalid_argument("Breukels' fits take their constants C1 to C19");
    Evaluated fits(kernel_breukels_tube,
                   {number(tube.radius), number(tube.pressure / 1e5),
                    Eigen::Map<const VectorXd>(tube.constants.data(), tube.constants.size())});
    for (const char *name : {"axial_stiffness", "shear_stiffness", "torsion_stiffness",
                             "bending_stiffness", "torsion_limit", "tip_limit"})
        if (double value = fits[name][0]; !(value > 0) || !std::isfinite(value))
            throw std::invalid_argument(
                "a tube of radius " + std::to_string(tube.radius) + " m at "
                + std::to_string(tube.pressure) + " Pa is outside the range of Breukels' fits: "
                + name + " is " + std::to_string(value));
    return fits;
}

SofteningLaw power_law(double knee, double limit, double exponent, double knee_slope) {
    return {Softening::POWER, limit, knee, exponent, knee_slope};
}

/// The root of Breukels' cantilever of `tube` at each of its tip's `deflections`.
Evaluated bent(const InflatedTube &tube, const Eigen::ArrayXd &deflections) {
    fits_of(tube);
    MatrixXd tubes(21, deflections.size());
    tubes.row(0).setConstant(tube.radius), tubes.row(1).setConstant(tube.pressure / 1e5);
    tubes.bottomRows(19).colwise() =
        Eigen::Map<const VectorXd>(tube.constants.data(), tube.constants.size());
    return Evaluated(kernel_breukels_bending, {deflections.matrix().transpose(), tubes});
}


/// A bending curve: moments [N m] over curvatures [1/m].
struct Curve {
    Eigen::ArrayXd curvature, moment;

    /// The part of it with moments between `low` and `high`.
    Curve between(double low, double high) const {
        std::vector<int> kept;
        for (int k = 0; k < moment.size(); k++)
            if (moment[k] > low && moment[k] < high) kept.push_back(k);
        return {curvature(kept), moment(kept)};
    }
};

/// Where `cost` is least between `low` and `high`, by golden-section search.
template <typename Cost>
double least(Cost cost, double low, double high) {
    constexpr int N_STEPS = 80;
    const double golden = (std::sqrt(5.0) - 1) / 2;
    for (int step = 0; step < N_STEPS; step++) {
        double left = high - golden * (high - low), right = low + golden * (high - low);
        (cost(left) < cost(right) ? high : low) = cost(left) < cost(right) ? right : left;
    }
    return (low + high) / 2;
}

} // namespace

TubeStiffness breukels_stiffness(const InflatedTube &tube) {
    Evaluated fits = fits_of(tube);
    return {fits["axial_stiffness"][0], fits["shear_stiffness"][0], fits["torsion_stiffness"][0],
            fits["bending_stiffness"][0]};
}

double fabric_bending_stiffness(const InflatedTube &tube, double membrane_stiffness) {
    return membrane_stiffness * M_PI * std::pow(tube.radius, 3);
}

TubeStiffness membrane_stiffness(const InflatedTube &tube, double membrane_stiffness) {
    double circumference = 2 * M_PI * tube.radius;
    return {membrane_stiffness * circumference,
            membrane_stiffness / (2 * (1 + POISSON_RATIO)) * circumference,
            fits_of(tube)["torsion_stiffness"][0],
            fabric_bending_stiffness(tube, membrane_stiffness)};
}

SofteningLaw breukels_torsion_law(const InflatedTube &tube) {
    return {Softening::ARCTANGENT, fits_of(tube)["torsion_limit"][0]};
}

SofteningLaw saturating_bending_law(const InflatedTube &tube) {
    return {Softening::EXPONENTIAL, fits_of(tube)["tip_limit"][0]};
}

SofteningLaw breukels_bending_law(const InflatedTube &tube) {
    Evaluated fits = fits_of(tube);
    double stiffness = fits["bending_stiffness"][0], collapse = fits["collapse"][0];
    Evaluated root = bent(tube, Eigen::ArrayXd::LinSpaced(N_SAMPLES, 0, collapse));
    Curve curve{root["curvature"].transpose(), root["moment"].transpose()};
    double limit = curve.moment[N_SAMPLES - 1], knee = 0.5 * limit;
    Curve tail = curve.between(knee, 0.999 * limit);
    Eigen::ArrayXd x = (knee / stiffness / tail.curvature).log();
    Eigen::ArrayXd y = ((limit - tail.moment) / (limit - knee)).log();
    double exponent = x.size() ? (x * y).sum() / x.square().sum() : 1;
    return power_law(knee, limit, exponent, exponent);
}

SofteningLaw comer_levy_bending_law(const InflatedTube &tube, double bending) {
    double knee = tube.pressure * M_PI * std::pow(tube.radius, 3) / 2, limit = 2 * knee;
    MatrixXd slack(4, N_SLACK);
    slack.row(0) = Eigen::RowVectorXd::LinSpaced(N_SLACK, 1e-3, M_PI - 1e-3);
    slack.row(1).setConstant(tube.radius), slack.row(2).setConstant(tube.pressure);
    slack.row(3).setConstant(bending / (M_PI * std::pow(tube.radius, 3)));
    Evaluated wrinkled(kernel_wrinkled_bending, {slack});
    Curve tail = Curve{wrinkled["curvature"].transpose(), wrinkled["moment"].transpose()}
                     .between(knee, NEAR_LIMIT * limit);
    auto law_of = [&](double exponent) {
        return power_law(knee, limit, exponent, knee / (limit - knee));
    };
    auto error = [&](double log_exponent) {
        Eigen::ArrayXd moment =
            law_moment(bending, law_of(std::exp(log_exponent)), tail.curvature);
        return (moment / tail.moment - 1).square().sum();
    };
    return law_of(std::exp(least(error, std::log(MIN_EXPONENT), std::log(MAX_EXPONENT))));
}

std::map<std::string, LawOf> torsion_laws() {
    return {{"linear", [](const InflatedTube &) { return SofteningLaw{}; }},
            {"breukels", breukels_torsion_law}};
}

std::map<std::string, LawOf> bending_laws(double bending) {
    return {{"linear", [](const InflatedTube &) { return SofteningLaw{}; }},
            {"breukels", breukels_bending_law},
            {"saturating", saturating_bending_law},
            {"comer_levy", [bending](const InflatedTube &tube) {
                 return comer_levy_bending_law(tube, bending);
             }}};
}

Eigen::ArrayXd law_moment(double rigidity, const SofteningLaw &law,
                          const Eigen::ArrayXd &strains) {
    MatrixXd laws(7, strains.size());
    laws.row(0) = strains.transpose(), laws.row(1).setConstant(rigidity);
    laws.bottomRows(5).colwise() = law.numbers();
    return evaluate(kernel_law_moment, {laws}).row(0).transpose();
}

Eigen::ArrayXd breukels_tip_force(const InflatedTube &tube, const Eigen::ArrayXd &deflections) {
    return bent(tube, deflections)["moment"].transpose(); // on an arm of 1 m
}

double breukels_collapse(const InflatedTube &tube) { return fits_of(tube)["collapse"][0]; }

} // namespace symawe
