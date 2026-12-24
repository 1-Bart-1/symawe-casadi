/// Winch laws: the reel-out acceleration `acc` [m/s^2] of a winch.
///
/// A model gives a winch law the `pull` [N] of its tethers on its point, world frame, and its
/// size `force`, the reel-out speed `reel_vel` [m/s], the mean `length` [m] of its tethers, the
/// motor `torque` [N m] and the `set_length` [m] it is given, its `friction` [N m] at the motor
/// and the `holding_torque` [N m] that keeps its speed; besides, by name, what a winch holds
/// (`drum_radius`, `gear_ratio`, `inertia`, `brake`, ...). Any other input is the law's own:
/// a number that the `dynamics` of the winch give and the model holds as `p.winch_<name>`, or,
/// where the kernel has an output `<name>_rate`, a state that the model holds as
/// `x.winch_<name>` and that starts as the `dynamics` give it, else at zero.
#include "kernel.hpp"

using namespace vsm;

namespace {

/// Reel-out acceleration of the drum under a motor torque beyond the holding one.
SX reeling(const Symbols &q, const SX &torque) {
    SX acc = q["drum_radius"] / q["gear_ratio"] * torque / q["inertia"];
    return if_else(q["brake"] > 0.5 || q["speed_controlled"] > 0.5, 0, acc);
}

const std::vector<Quantity> DRUM = {{"drum_radius"}, {"gear_ratio"}, {"inertia"},
                                    {"brake"},       {"speed_controlled"}};

std::vector<Quantity> with_drum(std::vector<Quantity> inputs) {
    inputs.insert(inputs.end(), DRUM.begin(), DRUM.end());
    return inputs;
}

/// The library's `TorqueWinch`, written again.
const Define plain_torque_winch{{
    "plain_torque_winch", with_drum({{"torque"}, {"holding_torque"}}), {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"acc", reeling(q, q["torque"] - q["holding_torque"])}};
    }}};

/// A winch whose generator brakes the motor with `generator_gain` [N m s/rad] times its speed.
const Define generator_winch{{
    "generator_winch", with_drum({{"reel_vel"}, {"torque"}, {"holding_torque"},
                                  {"generator_gain"}}), {},
    [](const Symbols &q) -> std::vector<Output> {
        SX motor_speed = q["reel_vel"] * q["gear_ratio"] / q["drum_radius"];
        SX torque = q["torque"] - q["generator_gain"] * motor_speed;
        return {{"acc", reeling(q, torque - q["holding_torque"])}};
    }}};

/// A winch whose motor torque `motor_torque` [N m] follows the torque it is set with a first
/// order lag of `motor_lag` [s].
const Define lagged_winch{{
    "lagged_winch", with_drum({{"torque"}, {"holding_torque"}, {"motor_torque"},
                               {"motor_lag"}}), {},
    [](const Symbols &q) -> std::vector<Output> {
        return {{"acc", reeling(q, q["motor_torque"] - q["holding_torque"])},
                {"motor_torque_rate", (q["torque"] - q["motor_torque"]) / q["motor_lag"]}};
    }}};

} // namespace
