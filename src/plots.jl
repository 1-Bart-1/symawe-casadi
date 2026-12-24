# The plots of the package. Their methods are in the extension SymAWECasADiMakieExt, which
# loads with MakieControlPlots.

export plot_geometry, plot_flight, plot_flight!, plot_wing, plot_sphere_trajectory,
    plot_body_frame, replay, record_flight

"""
    plot_geometry(model, x=nothing, p=nothing; tension=false, forces=true, frames=false,
                  radius=nothing, size=(900, 700))
    plot_geometry(system; more...)

A figure of the system in three dimensions at the state `x`, or of a [`System`](@ref) as it
is given: its points, segments and tubes, and the panels of its wings.

With `tension` the segments have the colour of their tension [N]. `forces` draws the force
of the air on every panel, the largest as long as the mean chord, and `frames` the axes x,
y and z of every wing and body. With a `radius` [m] only what is that near the middle of
the wings' panels is in view; without panels it is the first wing's origin, without a wing
the middle of the points.
"""
function plot_geometry end

"""
    plot_flight(model, states, p=nothing; outputs, dt=1 / model.run.sample_freq,
                point=nothing, label=nothing, size=(1200, 800))

A figure of a flight, such as the `states` of [`simulate!`](@ref), a column each `dt` [s]:
the path of the kite and, over time, each of the `outputs` on an axis of its own.

An output is a field of [`fields`](@ref), or `field => names` for the components of these
names only; angles are in degrees. By default they are elevation, azimuth, heading and
angle of attack of a wing and the force at every winch. The fields are evaluated with the
parameters `p`, or with column k of a matrix at state k. The path is that of every wing, or
of the `point` of this name, without either that of the last point. A `label` names the
flight in the legends, where each wing has a line under its name.
"""
function plot_flight end

"""
    plot_flight!(figure, model, states, p=nothing; outputs, dt, point, label)

Add another flight to a `figure` of [`plot_flight`](@ref) with the same `outputs`, so that
two are compared; give each its `label`.
"""
function plot_flight! end

"""
    plot_wing(model, x=nothing, p=nothing; wing=nothing, size=(800, 900))

A figure of a wing's solution along its span at the state `x`, a number for each panel over
where its middle lies along the wing's y axis [m]: the angle of attack [deg], the lift
coefficient its polar has there, the circulation [m²/s] that gives this lift on its chord
in its flow, and the force [N] of the air on it. The `wing` is one by number or name; by
default every wing with panels has a line under its name.
"""
function plot_wing end

"""
    plot_sphere_trajectory(model, states, p=nothing; label=nothing, size=(800, 800))
    plot_sphere_trajectory(model, flights; labels, size=(800, 800))

A figure of where each wing is seen from the point it flies about, in each of the `states`,
as a path on the unit sphere. Several `flights`, a matrix of states each, are drawn together
under their `labels`.
"""
function plot_sphere_trajectory end

"""
    plot_body_frame(model, x=nothing, p=nothing; wing=1, dir=:front, extra_points=nothing,
                    size=(800, 600))

A figure of the `wing` of this number or name in its own frame at the state `x`, seen from
the `:front`, the `:side` or the `:top`: its leading and trailing edge and the ends of its
struts [m]. The columns of `extra_points`, measured ones for example, are drawn over them.
"""
function plot_body_frame end

"""
    replay(model, states, p=nothing; dt=1 / model.run.sample_freq, more...)

The figure of [`plot_geometry`](@ref) with a slider that moves it through the `states` of a
flight, the time written beside it. `more` are the keywords of `plot_geometry`.
"""
function replay end

"""
    record_flight(path, model, states, p=nothing; dt=1 / model.run.sample_freq,
                  framerate=round(Int, 1 / dt), more...)

Write the flight through the `states` as a film at `path`, such as an `.mp4` or a `.gif`,
`framerate` states a second, and return the path. `more` are the keywords of
[`plot_geometry`](@ref).
"""
function record_flight end
