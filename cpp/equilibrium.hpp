/// The quasi-steady state of a kite system at rest, its pose held about the point it flies about.
#pragma once

#include "model.hpp"

namespace symawe {

struct EquilibriumSettings {
    double rtol = 1e-4;       ///< load to be left over the kite's weight plus its air load
    int max_iterations = 200; ///< Newton steps
    double move_limit = 0.25; ///< [m] a point moves in one of them
    double turn_limit = 0.2;  ///< [rad] a body turns in one of them
};

struct Equilibrium {
    VectorXd x;
    bool converged;
    int iterations;
    double residual; ///< the largest load left unbalanced [N], [N m]
    Vector3d moment; ///< [N m] about the base, world frame, that the pose is held against
};

/// The state at rest near `x`, at the parameters `p`, where nothing but a turn of the kite as one
/// piece about the `base` point is out of balance. The air's load follows the shape, the wing's
/// circulation included; pulleys whose brake is on and points and bodies that are held stay.
Equilibrium find_equilibrium(Model &model, const VectorXd &x, const VectorXd &p, int base,
                             const EquilibriumSettings &settings = {});

/// The state after flying for `duration` [s] in steps of `dt` from `x` with every winch braked and
/// a rigid wing held on its sphere about the world's origin.
VectorXd find_steady_state(Model &model, const VectorXd &x, const VectorXd &p, double duration,
                           double dt);

} // namespace symawe
