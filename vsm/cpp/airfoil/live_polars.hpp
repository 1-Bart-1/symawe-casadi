/// Polars of a wing's airfoils as they deform, sampled from NeuralFoil about the angle of attack
/// each panel flies at.
#pragma once

#include <memory>
#include <vector>

#include "neuralfoil.hpp"

namespace vsm {

/// The polar of every panel on angles of its own, (samples, panels).
struct SampledPolars {
    MatrixXd alpha; ///< [rad]
    MatrixXd cl, cd, cm;
    VectorXd confidence; ///< the lowest of each panel's samples
};

/// One airfoil per panel, deformed and sampled again as often as the wing changes shape.
class LivePolars {
public:
    /// `offsets` [rad] are the angles sampled about a panel's reference angle, ascending and on
    /// both sides of zero; the flow is tripped at the chord fractions `xtr_upper` and `xtr_lower`.
    LivePolars(std::shared_ptr<const NeuralFoil> network, std::vector<KulfanParameters> base,
               VectorXd offsets = default_offsets(), double n_crit = 9, int n_stations = 60,
               double xtr_upper = 1, double xtr_lower = 1);

    /// Every 3 degrees from -12 to 12 [rad].
    static VectorXd default_offsets();

    int n_panels() const { return base.size(); }
    /// Move both surfaces of each base airfoil by its column of `deflection`,
    /// (`basis.x`, panels), over chord.
    void deform(const MatrixXd &deflection);
    /// Go back to the base airfoils.
    void undeform() { deformed = base; }
    /// Sample the deformed airfoils about `alpha_ref` [rad].
    SampledPolars sample(const VectorXd &alpha_ref, const VectorXd &reynolds);
    /// Largest distance of `alpha` [rad] from the angles last sampled about, over the reach of
    /// the samples to their nearer side: beyond 1 a panel flies outside its polar.
    double drift(const VectorXd &alpha) const;
    /// Pressure coefficient of each deformed airfoil at `alpha` [rad] on the nodes of its contour.
    std::vector<VectorXd> pressure(const std::vector<Contour> &contours, const VectorXd &alpha,
                                   const VectorXd &reynolds) const;
    /// How far the deformation of `panel` moves its contour up at the chord fractions `x`.
    VectorXd shape_offset(int panel, const VectorXd &x) const;

    const std::shared_ptr<const NeuralFoil> network;
    const KulfanBasis basis;
    const std::vector<KulfanParameters> base;
    const VectorXd offsets;
    const double n_crit, xtr_upper, xtr_lower;
    std::vector<KulfanParameters> deformed;

private:
    void check_panels(int given, const char *what) const;

    VectorXd alpha_ref; ///< [rad] of the last samples
};

} // namespace vsm
