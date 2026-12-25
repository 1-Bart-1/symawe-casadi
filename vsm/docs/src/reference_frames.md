# Reference frames

All frames have x along the chord from the leading to the trailing edge, y along the span towards the right tip, which is on the left seen from the front, and z up.

- **CAD frame**: what the geometry is given in, with any origin, often the center of gravity or the bridle point.
- **Body frame (KA)**: the aft-right-up frame of [KiteUtils.jl](https://github.com/OpenSourceAWE/KiteUtils.jl). `BodyAerodynamics(wings; kite_body_origin)` places its origin in the CAD frame. The apparent wind `va_vec` [m/s], the turn rates `omega` [rad/s], and all forces and moments are in it.

The coefficients `cfx`, `cfy` and `cfz` belong to the force along the body axes. `cd` is along the apparent wind, `cl` along `va × y` and `cs` square to both, so they equal `cfx`, `cfz` and `cfy` only without angle of attack and sideslip.
