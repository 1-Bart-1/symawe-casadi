"""The V3 kite put crosswind, for the tests that fly it."""

CIRCLE = dict(elevation=33.0, azimuth=0.0, heading=90.0, azimuth_vel=-4.0)


def placed(model, stretch=1.0, **changed):
    """The V3 flying nose first across the wind, `stretch`ed away from the ground."""
    x = model.reposition(model.state(), {**CIRCLE, **changed}, update_vel=True)
    model.part(x, "x.pos")[:] *= stretch
    return x
