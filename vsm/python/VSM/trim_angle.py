"""The angles of attack at which a wing does not pitch."""

import numpy as np

from .core import library


def compute_trim_angle(body_aero, solver, side_slip=0.0, velocity_magnitude=10.0, roll_rate=0.0,
                       pitch_rate=0.0, yaw_rate=0.0, alpha_min=-5.0, alpha_max=15.0,
                       coarse_step=2.0, fine_tolerance=1e-3, reference_point=None):
    """The one stable trim of `body_aero` between `alpha_min` and `alpha_max` [deg], where the
    pitching moment about `reference_point`, by default that of the `solver`, changes sign.

    The moment is found every `coarse_step` [deg] and each change of its sign is halved to
    `fine_tolerance` [deg], at the sideslip `side_slip` [deg], the speed `velocity_magnitude`
    [m/s] and the rates [rad/s]. Raises a `LibraryError` where a solve does not converge.

    Returns the "trim_angle" [deg], "dCMy_dalpha" [1/rad], "is_stable" and "notes". Where the
    moment never changes sign it is the angle of the sweep with the least one, as "notes" tell.
    Raises a ValueError where no trim is stable, or more than one.
    """
    if coarse_step <= 0.0:
        raise ValueError("coarse_step must be positive")
    if alpha_max <= alpha_min:
        raise ValueError("alpha_max must be greater than alpha_min")
    point = solver.reference_point if reference_point is None else reference_point
    area, span, chord = body_aero.references()
    wings, settings = body_aero.as_wings(area, chord), solver.wing_settings(point)
    alpha = np.deg2rad(np.arange(alpha_min, alpha_max + coarse_step, coarse_step))

    def condition(angle):
        return library.Condition(velocity_magnitude, angle, np.deg2rad(side_slip),
                                 (roll_rate, pitch_rate, yaw_rate), point)

    start = np.zeros(body_aero.n_panels)
    pitching, trims, slopes = library.trim_angles(
        wings, settings, condition(0.0), alpha, np.deg2rad(fine_tolerance), start)
    if len(trims) == 0:
        trim, notes = alpha[np.argmin(np.abs(pitching))], "closest to zero"
        slope = library.wing_derivatives(wings, settings, condition(trim), span, chord,
                                         start)[1][4, 0]
    else:
        stable, notes = np.flatnonzero(slopes < 0), "sign change"
        if len(stable) != 1:
            raise ValueError("Multiple stable trim points found." if len(stable)
                             else "No stable trim point found: dCMy/dalpha is positive at all.")
        trim, slope = trims[stable[0]], slopes[stable[0]]
    return {"trim_angle": float(np.rad2deg(trim)), "dCMy_dalpha": float(slope),
            "is_stable": bool(slope < 0.0), "notes": notes}
