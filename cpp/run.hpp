/// Running a model: whether it can, with its winches held and its kite put back, and its state
/// on file.
#pragma once

#include <string>
#include <string_view>

#include "model.hpp"

namespace symawe {

/// Throw where the state `x` or the parameters `p` would break a run, all that is wrong in one
/// message, and return a line for each number that is only suspicious.
std::string check_run(Model &model, const VectorXd &x, const VectorXd &p);

struct Simulation {
    double dt;                ///< [s] of a step
    MatrixXd torque;          ///< [N m] added to what holds each winch, (winches, steps)
    double torque_damp = 0.9; ///< share of a step's holding torque that is the last step's
    int reposition_every = 0; ///< steps after which the kite is put back, or 0
    std::vector<Transform> transforms; ///< where to
};

/// The states after each step of a flight from `x`, a column each, every winch under the torque
/// that holds it and the simulation's own.
MatrixXd simulate(Model &model, const VectorXd &x, VectorXd p, const Simulation &simulation);

/// A state and parameters as a JSON document that names whose each number is, and the numbers
/// of one read back, refused unless it is of the same fields and components.
std::string write_state(const Model &model, const VectorXd &x, const VectorXd &p);
std::pair<VectorXd, VectorXd> read_state(const Model &model, std::string_view text);

/// The file that a project document names under `system` `entry`.
std::string project_file(std::string_view text, const std::string &entry);

} // namespace symawe
