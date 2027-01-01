/// Running a model: whether it can, with its winches held and its kite put back, and its state,
/// flight and log on file.
#pragma once

#include <functional>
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
    int reposition_every = 0; ///< steps of the flight after which the kite is put back, or 0
    std::vector<Transform> transforms; ///< where to
    bool goes_on = false; ///< whether it is the model's flight, a simulation's, gone on with
};

/// Fly from `x`, every winch under the torque that holds it and the simulation's own, and `keep`
/// the state after each step as it is flown. The run is checked first as by `check_run`, and the
/// model warns of what that finds suspicious. One that goes on takes the flight where the model
/// is, as the simulation that flew it there would have, and neither reads `x` nor checks.
void simulate(Model &model, const VectorXd &x, VectorXd p, const Simulation &simulation,
              const std::function<void(const VectorXd &)> &keep);

/// A state and parameters as a JSON document that names whose each number is, and the numbers
/// of one read back, refused unless it is of the same fields and components.
std::string write_state(const Model &model, const VectorXd &x, const VectorXd &p);
std::pair<VectorXd, VectorXd> read_state(const Model &model, std::string_view text);

/// Where the model's flight is as a JSON document, a state's with the constants and what going on
/// depends on; and a model put there, to fly on as the one that wrote it would have.
std::string write_flight(const Model &model);
void read_flight(Model &model, std::string_view text);

/// A log as a JSON document, every number as it is, and read back.
std::string write_log(const FlightLog &log);
FlightLog read_log(std::string_view text);

/// How far the segments in tension are stretched, as shares of their rest lengths: the largest,
/// the mean, and the segment of the largest, -1 where none is in tension. The segments of a
/// pulley's rope count as one, under the index of the first.
struct StretchStats {
    double largest = 0, mean = 0;
    int segment = -1;
};
StretchStats segment_stretch_stats(Model &model, const VectorXd &x, const VectorXd &p);

/// The file that a project document names under `system` `entry`.
std::string project_file(std::string_view text, const std::string &entry);

} // namespace symawe
