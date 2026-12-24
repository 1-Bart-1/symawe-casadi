/// Aero laws: the force `force_b` [N] of the air on a rigid wing and its moment `moment_b` [N m]
/// about the origin of the wing's body, both in the frame of that body.
///
/// A model gives an aero law the velocity `inflow_b` [m/s] of the air past the wing in its frame,
/// the angle of attack `alpha` and the side slip `beta` [rad] of that, the air's density `rho`
/// [kg/m^3], the wing's turn rate `omega_b` [rad/s] and its `axes`, the nine numbers of the
/// rotation from its frame to the world column by column; besides, by name, what a wing holds
/// (`drag_frac`, ...). Any other input is the law's own number: the wing's `aero_mode` gives it,
/// and the model holds it as `p.wing_<name>`.
#include "kernel.hpp"

using namespace vsm;

namespace {

/// A wing of an `area` [m^2] whose lift coefficient is `lift_slope` [1/rad] times its angle of
/// attack, the lift square to the inflow and to the span, and whose drag coefficient is
/// `drag_coeff`.
const Define slender_wing{{
    "slender_wing", {{"inflow_b", 3}, {"rho"}, {"alpha"}, {"area"}, {"lift_slope"},
                     {"drag_coeff"}}, {},
    [](const Symbols &q) -> std::vector<Output> {
        SX inflow = q["inflow_b"], span = SX(std::vector<double>{0, 1, 0});
        SX across = cross(inflow, span);
        SX pressure = 0.5 * q["rho"] * q["area"] * sqrt(sumsqr(inflow));
        SX lift = q["lift_slope"] * q["alpha"] * sqrt(sumsqr(inflow) / sumsqr(across)) * across;
        return {{"force_b", pressure * (lift + q["drag_coeff"] * inflow)},
                {"moment_b", SX::zeros(3)}};
    }}};

} // namespace
