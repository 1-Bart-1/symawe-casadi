/// Assembly of a kite system into one model: x' = f(x, p).
#pragma once

#include "network.hpp"
#include "system.hpp"

namespace symawe {

/// Fields that give the wing's flow to the Vortex-Step-Method, wing body frame.
inline const std::vector<std::string> SECTION_FIELDS = {"le_b", "te_b", "inflow_b"};
/// Parameters that take its solution.
inline const std::vector<std::string> CIRCULATION_FIELDS = {"p.induced_vel", "p.chord_weight"};

/// The equations of motion of a kite system as a network: the fields `x.*` of the state, `p.*`
/// of the parameters and `d.*` of the state's rates, and what lies between them.
///
/// The state holds the free points' positions and velocities, the pulleys' split and rope
/// speed, the tethers' rest lengths, the winches' reel-out speeds and the bodies' poses and
/// motions; the parameters the segments' rest lengths, the winches' torques, and the wing's
/// induced velocity (body frame) and chord weights.
Network wire(const KiteSystem &system);

/// Indices of the points that move on their own, in the order the state holds them.
Indices free_points(const KiteSystem &system);

/// The state of the system as given: its positions, at rest.
std::vector<double> initial_state(const KiteSystem &system, const Network &network);

/// The segments' rest lengths, zero torque and induced velocity, and the mesh's chord weights.
std::vector<double> initial_parameters(const KiteSystem &system, const Network &network);

} // namespace symawe
