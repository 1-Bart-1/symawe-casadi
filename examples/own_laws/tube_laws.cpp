/// Tube laws: the force [N] of a tube on its two bodies, `force_a` and `force_b`, and its
/// moment [N m] about their origins, `moment_a` and `moment_b`, world frame.
///
/// A model gives a tube law the state of both bodies, `pos` [m], `vel` [m/s], `quat` (body to
/// world, scalar first) and `omega_b` [rad/s] (body frame), each ending in `_a` or `_b`; as
/// constants how the tube was placed (`rest_length`, `axes`, `rest_rot_a`, `rest_rot_b`,
/// `rest_rotation`, `rest_origin_offset`) and, by name, what a tube holds (`axial_stiffness`,
/// `damping`, `anchor_a`, ...). Any other input or constant is the law's own number: the tube's
/// `model` gives it, and the model holds it as `p.tube_<name>` or `c.tube_<name>`, or, where the
/// kernel has an output `<name>_rate`, a state that the model holds as `x.tube_<name>` and that
/// starts as the `model` gives it, else at zero.
#include "kernel.hpp"

using namespace vsm;

namespace {

/// A tie between the origins of the two bodies: a spring of `tie_stiffness` [N/m] that is slack
/// where they meet, damped by `tie_damping` [N s/m].
const Define tie{{
    "tie", {{"pos_a", 3}, {"vel_a", 3}, {"pos_b", 3}, {"vel_b", 3}, {"tie_stiffness"},
            {"tie_damping"}}, {},
    [](const Symbols &q) -> std::vector<Output> {
        SX force = q["tie_stiffness"] * (q["pos_b"] - q["pos_a"])
                   + q["tie_damping"] * (q["vel_b"] - q["vel_a"]);
        return {{"force_a", force}, {"moment_a", SX::zeros(3)},
                {"force_b", -force}, {"moment_b", SX::zeros(3)}};
    }}};

/// A `tie` whose spring is slack where the second body is `tie_creep` [m] from the first, an
/// offset that follows theirs within `tie_relaxation` [s].
const Define relaxing_tie{{
    "relaxing_tie", {{"pos_a", 3}, {"vel_a", 3}, {"pos_b", 3}, {"vel_b", 3}, {"tie_stiffness"},
                     {"tie_damping"}, {"tie_relaxation"}, {"tie_creep", 3}}, {},
    [](const Symbols &q) -> std::vector<Output> {
        SX held = q["pos_b"] - q["pos_a"] - q["tie_creep"];
        SX force = q["tie_stiffness"] * held + q["tie_damping"] * (q["vel_b"] - q["vel_a"]);
        return {{"force_a", force}, {"moment_a", SX::zeros(3)},
                {"force_b", -force}, {"moment_b", SX::zeros(3)},
                {"tie_creep_rate", held / q["tie_relaxation"]}};
    }}};

} // namespace
