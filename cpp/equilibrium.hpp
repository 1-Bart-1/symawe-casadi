/// The quasi-steady state of a kite system, at rest or flying crosswind.
#pragma once

#include "model.hpp"

namespace symawe {

struct EquilibriumSettings {
    /// The point the pose of each wing's kite, its elevation, azimuth and heading, is held about,
    /// one for a system without a wing; without any the kites turn until they are in balance by
    /// themselves. What moves belongs to a kite as `kites_of` has it.
    Indices bases = {};
    /// Whether the kite flies at the velocity that keeps it from speeding up, instead of resting.
    bool flying = false;
    double turn_rate = 0; ///< [rad/s] of a flying kite about its tether, 0 on a great circle
    /// Of the circulation the search starts from, and again where it has found balance; else it
    /// starts from what the model holds. Each other solve follows on from the last.
    std::optional<Branch> branch = {};
    double rtol = 1e-4; ///< load to be left over the weight, the air's and the external loads
    int max_iterations = 200; ///< Newton steps
    double move_limit = 0.25; ///< [m] a point moves in one of them
    double turn_limit = 0.2;  ///< [rad] a body turns in one of them
    double speed_limit = 0.2; ///< change of speed in one of them, over the speed or 1 m/s
};

/// What holds a kite where `find_equilibrium` found it.
struct KiteBalance {
    Vector3d moment;        ///< [N m] about the base, world frame, that the pose is held against
    Vector3d velocity;      ///< [m/s] of the kite's centre of mass
    double steering_moment; ///< [N m] about the tether that steering has to supply
    double sideslip; ///< [rad] from where the nose points to the course, NaN without either
};

struct Equilibrium {
    VectorXd x;
    bool converged;
    int iterations;
    double residual;                ///< the largest load left unbalanced [N], [N m]
    std::vector<KiteBalance> kites; ///< one for each wing, or one
};

/// The quasi-steady state near `x`, at the parameters `p`: at rest, or each kite moving as one
/// piece about its base with the centripetal load of that motion on every part. The tethers
/// keep their lengths. The air's load follows the shape, the wing's circulation included;
/// damping against the ground and the wing's lag take no part. Pulleys whose brake is on and
/// points and bodies that are held stay.
///
/// A flying kite starts from the velocity it has in `x`. Holding the pose takes no moment but
/// one about its tether, and none of its winches may be free to reel.
Equilibrium find_equilibrium(Model &model, const VectorXd &x, const VectorXd &p,
                             const EquilibriumSettings &settings);

/// The parameters `p` with external loads added on the kite of the wing `kite` that turn it
/// about the line from its point of `bases`, as `EquilibriumSettings` has them, to its centre of
/// mass in the state `x` with the `moment` [N m], shared by inertia. The `steering_moment` of an
/// equilibrium keeps its heading held.
VectorXd steer(Model &model, const VectorXd &x, VectorXd p, const Indices &bases, int kite,
               double moment);

/// The state after flying for `duration` [s] in steps of `dt` from `x` with every winch braked and
/// a rigid wing held on its sphere about the world's origin, the aerodynamics solved at every
/// step.
VectorXd find_steady_state(Model &model, const VectorXd &x, const VectorXd &p, double duration,
                           double dt);

} // namespace symawe
