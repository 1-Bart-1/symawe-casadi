/// Assembly of a kite system into one model: x' = f(x, p).
#pragma once

#include "network.hpp"
#include "system.hpp"

namespace symawe {

using namespace vsm;

/// Fields that give the flow of the wings of the `system` that fly by panels to the
/// Vortex-Step-Method, each in its wing's body frame.
std::vector<std::string> section_fields(const KiteSystem &system);
/// What the wings of the `system` hold over a step in their body frames: each field, and the
/// parameter that holds it. With `AeroMode::DIRECT` the panels' forces [N] at the edges of a
/// wing's struts, or of a rigid wing their force [N] and moment [N m] on the wing at its origin
/// and their moments on its stations; with `AeroMode::PRESSURE` the traction [N] of their
/// surfaces on the ribs' points and its moment [N m] and arm [m]; with `AeroMode::LINEARIZED` the
/// coefficients of the wing and its stations and what they are linear in, whose derivatives
/// `p.aero_jacobian` holds.
std::vector<std::pair<std::string, std::string>> held_fields(const KiteSystem &system);

/// Where the numbers of one wing lie in the fields that hold those of all wings one after the
/// other: its own column, those of its panels, the sections between them, its struts, stations
/// and flaps, the pairs of a panel and a point that its surface loads, and of a linearized wing
/// its inputs, its coefficients and the derivatives of these to each input in turn.
struct WingPart {
    Indices whole, panels, sections, struts, stations, flaps, pairs, inputs, coefficients, slopes;

    /// The columns of a field that the wing holds over a step.
    const Indices &held(const std::string &field) const;
};
std::vector<WingPart> parts_of(const KiteSystem &system);
/// Coefficients of a linearized wing before those of its stations, lift, drag, side force and
/// the moment about each axis, and their inputs before the stations' twists, the angle of attack,
/// the side slip and the turn rate about each axis.
constexpr int N_WING_COEFFICIENTS = 6, N_FLOW_INPUTS = 5;

/// The kinds of stages that are idle at times: the height profile of the wind under the
/// constant law, and the confinement of the points while none is fixed.
enum IdleKind { WIND_PROFILE, CONFINEMENT };

/// A network whose fields know the components their columns belong to.
struct KiteNetwork : Network {
    std::map<std::string, std::vector<std::string>> names; ///< per field, where it has them
    std::map<std::string, Indices> owners; ///< of the state's fields that not all have a column of
    std::vector<WingPart> wings; ///< where each wing's numbers lie
    std::vector<std::string> law_states; ///< the fields of the states of laws, after `x.`

    /// The name of the component that `column` of the field `name` belongs to.
    const std::string &component(const std::string &name, int column) const;
};

/// The equations of motion of a kite system as a network: the fields `x.*` of the state, `p.*`
/// of the parameters, `c.*` of what the kernels take for constant and yet may change, and `d.*`
/// of the state's rates, and what lies between them.
///
/// The state holds the free points' positions and velocities, the pulleys' split and rope
/// speed, the tethers' rest lengths, the winches' reel-out speeds, the bodies' poses and
/// motions and last the states of the laws that components follow; the parameters what
/// `Parameters` lists, the winches' torques and set lengths, and last the wings' induced
/// velocity (body frames) and chord weights.
KiteNetwork wire(const KiteSystem &system);

/// The centre line of every tube between its bodies at `body_pos` [m] and `body_quat`, a column
/// per body: where a point riding it is at each of `n_parts` equal parts of its chord, their
/// ends included, tube after tube.
Eigen::Matrix3Xd tube_lines(const KiteSystem &system, const MatrixXd &body_pos,
                            const MatrixXd &body_quat, int n_parts);

/// Indices of the points that move on their own, in the order the state holds them.
Indices free_points(const KiteSystem &system);

struct Initial {
    std::vector<double> state, parameters;
};

/// The state of the system as given, in steady flow. And its parameters: what the system gives,
/// no induced velocity, and the mesh's chord weights.
Initial initial_values(const KiteSystem &system, const Network &network);

} // namespace symawe
