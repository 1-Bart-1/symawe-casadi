/// Assembly of a kite system into one model: x' = f(x, p).
#pragma once

#include "network.hpp"
#include "system.hpp"

namespace symawe {

using namespace vsm;

/// Fields that give the wing's flow to the Vortex-Step-Method, wing body frame.
inline const std::vector<std::string> SECTION_FIELDS = {"le_b", "te_b", "inflow_b"};
/// The panels' forces [N] at the edges of the wing's struts, wing body frame, and the parameters
/// that hold them over a step with `AeroMode::DIRECT`.
inline const std::vector<std::string> STRUT_FORCES = {"strut_force_le", "strut_force_te"};
inline const std::vector<std::string> HELD_FORCES = {"p.held_force_le", "p.held_force_te"};

/// A network whose fields know the components their columns belong to.
struct KiteNetwork : Network {
    std::map<std::string, std::vector<std::string>> names; ///< per field, where it has them

    /// The name of the component that `column` of the field `name` belongs to.
    const std::string &component(const std::string &name, int column) const;
};

/// The equations of motion of a kite system as a network: the fields `x.*` of the state, `p.*`
/// of the parameters and `d.*` of the state's rates, and what lies between them.
///
/// The state holds the free points' positions and velocities, the pulleys' split and rope
/// speed, the tethers' rest lengths, the winches' reel-out speeds and the bodies' poses and
/// motions; the parameters what `Parameters` lists, the winches' torques and set lengths, and
/// last the wing's induced velocity (body frame) and chord weights.
KiteNetwork wire(const KiteSystem &system);

/// Indices of the points that move on their own, in the order the state holds them.
Indices free_points(const KiteSystem &system);


struct Initial {
    std::vector<double> state, parameters;
};

/// The state of the system as given: its positions, at rest, in steady flow. And its
/// parameters: what the system gives, zero torque and induced velocity, the winches' set
/// lengths where they are, and the mesh's chord weights.
Initial initial_values(const KiteSystem &system, const Network &network);

} // namespace symawe
