/// Aero laws: the force `force_b` [N] of the air on a rigid wing and its moment `moment_b` [N m]
/// about the origin of the wing's body, both in the frame of that body.
///
/// A model gives an aero law the velocity `inflow_b` [m/s] of the air past the wing in its frame,
/// the angle of attack `alpha` and the side slip `beta` [rad] of that, the air's density `rho`
/// [kg/m^3], the wing's turn rate `omega_b` [rad/s] and its `axes`, the nine numbers of the
/// rotation from its frame to the world column by column; besides, by name, what a wing holds
/// (`drag_frac`, ...). Any other input is the law's own number: the wing's `aero_mode` gives it,
/// and the model holds it as `p.wing_<name>`, or, where the kernel has an output `<name>_rate`, a
/// state that the model holds as `x.wing_<name>` and that starts as the `aero_mode` gives it,
/// else at zero.
///
/// Panel laws: the forces `force_le` and `force_te` [N] of the air on the leading and the
/// trailing edge of a panel of a wing, in the wing's frame, which the model takes to the wing's
/// points as the wing's `aero_mode` says.
///
/// A model gives a panel law the corners of the panel `le_1`, `te_1`, `le_2`, `te_2` [m] and
/// where along the span its chord is taken, `chord_weight`; the `inflow` [m/s] it meets and
/// the velocity `induced_vel` [m/s] that the wing's circulation adds to that, the air's
/// density `rho`, the angle of attack `alpha` [rad] and the lines `polar_lines` of the
/// library's polars there, each coefficient's value at zero and its slope; `deficiency` [rad]
/// and `inflow_gap` [m/s] where the wing lags or its flow curves; as constants the wing's span
/// direction `spanwise` and its `force_scale`. Its own numbers are the wing's, one for all its
/// panels.
#include "components.hpp"
#include "kernel.hpp"

using namespace vsm;
using namespace symawe::physics;

namespace {

/// The force of the air on a wing of an `area` [m^2] whose lift coefficient is `lift_slope`
/// [1/rad] times the angle of attack `alpha`, the lift square to the inflow and to the span, and
/// whose drag coefficient is `drag_coeff`.
SX slender_force(const Symbols &q, const SX &alpha) {
    SX inflow = q["inflow_b"], span = SX(std::vector<double>{0, 1, 0});
    SX across = cross(inflow, span);
    SX pressure = 0.5 * q["rho"] * q["area"] * sqrt(sumsqr(inflow));
    SX lift = q["lift_slope"] * alpha * sqrt(sumsqr(inflow) / sumsqr(across)) * across;
    return pressure * (lift + q["drag_coeff"] * inflow);
}

const std::vector<Quantity> SLENDER = {{"inflow_b", 3}, {"rho"},        {"alpha"},
                                       {"area"},        {"lift_slope"}, {"drag_coeff"}};

/// A wing of the `slender_force` at its angle of attack.
const Define slender_wing{{
    "slender_wing", SLENDER, {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"force_b", slender_force(q, q["alpha"])}, {"moment_b", SX::zeros(3)}};
    }}};

std::vector<Quantity> with_lag(std::vector<Quantity> inputs) {
    inputs.insert(inputs.end(), {{"alpha_lag"}, {"felt_alpha"}});
    return inputs;
}

/// A slender wing whose lift goes by the angle `felt_alpha` [rad], which follows its angle of
/// attack with a first order lag of `alpha_lag` [s].
const Define lagging_wing{{
    "lagging_wing", with_lag(SLENDER), {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"force_b", slender_force(q, q["felt_alpha"])}, {"moment_b", SX::zeros(3)},
                {"felt_alpha_rate", (q["alpha"] - q["felt_alpha"]) / q["alpha_lag"]}};
    }}};

/// The library's panel of polars, written again, with `lift_gain` times its lift.
const Define polar_panel{{
    "polar_panel",
    {{"le_1", 3}, {"te_1", 3}, {"le_2", 3}, {"te_2", 3}, {"chord_weight"}, {"inflow", 3},
     {"induced_vel", 3}, {"rho"}, {"polar_lines", 6}, {"lift_gain"}},
    {{"spanwise", 3}, {"force_scale"}},
    [](const Symbols &q) -> std::vector<Output> {
        PanelAxes panel({q["le_1"], q["te_1"], q["le_2"], q["te_2"], q["chord_weight"]});
        SX inflow = q["inflow"] + q["induced_vel"], lines = q["polar_lines"];
        SX alpha = panel_angle_of_attack(panel, inflow);
        auto coefficient = [&](int k) { return lines(2 * k) + lines(2 * k + 1) * alpha; };
        auto [force_le, force_te] =
            panel_forces(panel, inflow, q["rho"], alpha, q["lift_gain"] * coefficient(0),
                         coefficient(1), coefficient(2), q["spanwise"], q["force_scale"]);
        return {{"force_le", force_le}, {"force_te", force_te}};
    }}};

} // namespace
