"""
Kite systems from awesIO structure documents, flown, linearized and trimmed by the compiled
library `symawe_casadi`.

Arrays hold one column per point, segment, panel or other component.
"""
module SymAWECasADi

using SparseArrays

export System, read_system, write_system, component_names, split_lines!, split_tubes!,
    remove_wing!
export Model, VortexSettings, fields, free_points, segment_points, segment_winches,
    tube_bodies, state, parameters, part
export evaluate, rate, linearize, find_trim, start!, step!, fly!, set_timed!, statistics
export Wing, solve!, sensitivity, coefficients
export plot_kite, plot_flight, plot_circulation

const library = joinpath(dirname(@__DIR__), "deps", "usr", "lib", "libsymawe_casadi.so")

last_error() = unsafe_string(@ccall library.symawe_last_error()::Cstring)

"""The `result` of a call, or the library's message thrown where it says that it failed."""
checked(result::Integer) = result == -1 ? error(last_error()) : Int(result)
checked(result) = result == C_NULL ? error(last_error()) : result

"""An object of the library, freed with its last reference here."""
abstract type Handle end
Base.unsafe_convert(::Type{Ptr{Cvoid}}, object::Handle) = object.handle

"""`array` as doubles, refused unless it has the `shape`."""
function doubles(array, shape, what)
    size(array) == shape ||
        throw(DimensionMismatch("expected $(join(shape, " by ")) $what, not " *
                                join(size(array), " by ")))
    return convert(Array{Float64}, array)
end

# ---- kite systems ----

"""
    System(structure, settings; conditions=nothing)

The kite system of the YAML text `structure`, with defaults from the YAML text `settings`.

`conditions`, a JSON or YAML text, may give the wind (`wind_ground`, `profile_law`, `h_ref`,
`alpha`, `z0`, `rho_0`, `g`), the brakes of the winches (`winch_brake`) and the wing's
aerodynamic mesh (`mesh`).
"""
mutable struct System <: Handle
    handle::Ptr{Cvoid}
    function System(structure, settings; conditions=nothing)
        handle = @ccall library.symawe_read_system(
            structure::Cstring, settings::Cstring,
            something(conditions, "")::Cstring)::Ptr{Cvoid}
        return finalizer(new(checked(handle))) do system
            @ccall library.symawe_free_system(system::Ptr{Cvoid})::Cvoid
        end
    end
end

"""
    read_system(structure, settings; conditions=nothing)

The [`System`](@ref) of the files at these paths.
"""
function read_system(structure, settings; conditions=nothing)
    text = isnothing(conditions) ? nothing : read(conditions, String)
    return System(read(structure, String), read(settings, String); conditions=text)
end

"""
    write_system(path, system, name)

Write the `system`, which must have no wing, as the structure document `name`.
"""
function write_system(path, system::System, name)
    text = checked(@ccall library.symawe_write_system(system::Ptr{Cvoid},
                                                      name::Cstring)::Ptr{UInt8})
    try
        write(path, unsafe_string(text))
    finally
        @ccall library.symawe_free_text(text::Ptr{UInt8})::Cvoid
    end
    return path
end

"""
    component_names(system, kind)

The names of the components of a `kind`, in order: "points", "segments", "pulleys",
"tethers", "winches", "bodies" or "tubes".
"""
function component_names(system::System, kind)
    count = checked(@ccall library.symawe_count(system::Ptr{Cvoid}, kind::Cstring)::Cint)
    name(k) =
        @ccall library.symawe_name(system::Ptr{Cvoid}, kind::Cstring, k::Cint)::Cstring
    return [unsafe_string(checked(name(k))) for k in 0:count-1]
end

"""
    split_lines!(system, n_parts)

Split every line that carries drag and runs over no pulley into `n_parts` segments, as stiff
and as heavy together as the line.
"""
function split_lines!(system::System, n_parts)
    checked(@ccall library.symawe_split_lines(system::Ptr{Cvoid}, n_parts::Cint)::Cint)
    return system
end

"""
    split_tubes!(system, n_parts)

Split every tube into `n_parts` elements of equal length, joined by new bodies that each
have `1/n_parts` of the mean mass of the tube's end bodies.
"""
function split_tubes!(system::System, n_parts)
    checked(@ccall library.symawe_split_tubes(system::Ptr{Cvoid}, n_parts::Cint)::Cint)
    return system
end

"""
    remove_wing!(system)

Take the wing's frame and aerodynamics off, leaving its points and lines.
"""
function remove_wing!(system::System)
    checked(@ccall library.symawe_remove_wing(system::Ptr{Cvoid})::Cint)
    return system
end

# ---- models ----

struct VortexOptions
    relaxation::Cdouble
    rtol::Cdouble
    max_iterations::Cint
    core_fraction::Cdouble
end

"""
    VortexSettings(; relaxation, rtol, max_iterations, core_fraction)

How a wing's circulation is solved, by relaxed fixed-point iteration: the factor of each
update, the unrelaxed change to stop at over the largest circulation, the iterations allowed
and the core radius of a bound vortex over its length. What is not given takes the library's
default.
"""
struct VortexSettings
    options::VortexOptions
    function VortexSettings(; given...)
        defaults = @ccall library.symawe_default_vortex_settings()::VortexOptions
        names = fieldnames(VortexOptions)
        issubset(keys(given), names) || throw(ArgumentError("the settings are $names"))
        return new(VortexOptions((get(given, n, getfield(defaults, n)) for n in names)...))
    end
end

"""
    Model(system; vortex=nothing)

The model x' = f(x, p) of a [`System`](@ref), which later changes of the system do not
reach.

With [`VortexSettings`](@ref) as `vortex` the wing's circulation is solved wherever the
model is evaluated and at the start of every step; without, the parameters `p.induced_vel`
and `p.chord_weight` give its effect.

The model's quantities are [`fields`](@ref) by name: `x.*` make up the state, `p.*` the
parameters and `d.*` the state's rate. A model is used by one task at a time; give each its
own `copy`.
"""
mutable struct Model <: Handle
    handle::Ptr{Cvoid}
    n_states::Int
    n_parameters::Int
    function Model(handle::Ptr{Cvoid})
        n_states = @ccall library.symawe_n_states(checked(handle)::Ptr{Cvoid})::Cint
        n_parameters = @ccall library.symawe_n_parameters(handle::Ptr{Cvoid})::Cint
        return finalizer(new(handle, n_states, n_parameters)) do model
            @ccall library.symawe_free_model(model::Ptr{Cvoid})::Cvoid
        end
    end
end

function Model(system::System; vortex=nothing)
    options = isnothing(vortex) ? C_NULL : Ref(vortex.options)
    return Model(@ccall library.symawe_build_model(
        system::Ptr{Cvoid}, options::Ptr{VortexOptions})::Ptr{Cvoid})
end

Base.copy(model::Model) =
    Model(@ccall library.symawe_copy_model(model::Ptr{Cvoid})::Ptr{Cvoid})

"""
    fields(model)

The names of the model's quantities.
"""
function fields(model::Model)
    count = @ccall library.symawe_n_fields(model::Ptr{Cvoid})::Cint
    name(k) = @ccall library.symawe_field_name(model::Ptr{Cvoid}, k::Cint)::Cstring
    return [unsafe_string(name(k)) for k in 0:count-1]
end

"""Rows and columns of a `field`, one column per component, and the numbers that come before
it in the state or parameters."""
function layout(model::Model, field)
    size, count, first = Ref{Cint}(), Ref{Cint}(), Ref{Cint}()
    checked(@ccall library.symawe_field_shape(model::Ptr{Cvoid}, field::Cstring,
                                              size::Ref{Cint}, count::Ref{Cint},
                                              first::Ref{Cint})::Cint)
    return Int(size[]), Int(count[]), Int(first[])
end

"""
    free_points(model)

The indices of the points that `x.pos` and `x.vel` hold.
"""
function free_points(model::Model)
    points = zeros(Cint, layout(model, "x.pos")[2])
    checked(@ccall library.symawe_free_points(model::Ptr{Cvoid}, points::Ptr{Cint})::Cint)
    return Int.(points) .+ 1
end

"""
    segment_points(model)

The indices of the two points that each segment joins, (2, segments).
"""
function segment_points(model::Model)
    points = zeros(Cint, 2, layout(model, "p.rest_length")[2])
    checked(@ccall library.symawe_segment_points(model::Ptr{Cvoid},
                                                 points::Ptr{Cint})::Cint)
    return Int.(points) .+ 1
end

"""
    segment_winches(model)

The index of the winch whose tether each segment belongs to, 0 where it has none.
"""
function segment_winches(model::Model)
    winches = zeros(Cint, layout(model, "p.rest_length")[2])
    checked(@ccall library.symawe_segment_winches(model::Ptr{Cvoid},
                                                  winches::Ptr{Cint})::Cint)
    return Int.(winches) .+ 1
end

"""
    tube_bodies(model)

The indices of the two bodies that each tube joins, (2, tubes).
"""
function tube_bodies(model::Model)
    bodies = zeros(Cint, 2, @ccall library.symawe_n_tubes(model::Ptr{Cvoid})::Cint)
    checked(@ccall library.symawe_tube_bodies(model::Ptr{Cvoid}, bodies::Ptr{Cint})::Cint)
    return Int.(bodies) .+ 1
end

"""
    part(model, vector, field)

The columns of the `field` `x.*` in the state, or `p.*` in the parameters, `vector`; what is
written to them is written to the vector.
"""
function part(model::Model, vector, field)
    rows, columns, offset = layout(model, field)
    offset < 0 && throw(KeyError(field))
    return reshape(view(vector, offset+1:offset+rows*columns), rows, columns)
end

function with_parts(model, vector, prefix, parts)
    for (name, value) in parts
        field = "$prefix$name"
        part(model, vector, field) .=
            value isa AbstractVector ? reshape(value, layout(model, field)[1:2]) : value
    end
    return vector
end

"""
    state(model; parts...)

The state of the system as given, at rest, but for the `parts` given by name, such as `vel`;
one number fills its part.
"""
function state(model::Model; parts...)
    x = zeros(model.n_states)
    checked(@ccall library.symawe_initial_state(model::Ptr{Cvoid}, x::Ptr{Cdouble})::Cint)
    return with_parts(model, x, "x.", parts)
end

"""
    parameters(model; parts...)

The parameters of the system as given but for the `parts` given by name, such as `torque`;
one number fills its part.
"""
function parameters(model::Model; parts...)
    p = zeros(model.n_parameters)
    checked(@ccall library.symawe_initial_parameters(model::Ptr{Cvoid},
                                                     p::Ptr{Cdouble})::Cint)
    return with_parts(model, p, "p.", parts)
end

given_state(model, x) = doubles(x, (model.n_states,), "states")
given_parameters(model, p) = doubles(p, (model.n_parameters,), "parameters")

"""
    evaluate(model, x, p, fields...)

The `fields` at the state `x` and parameters `p`, by name.
"""
function evaluate(model::Model, x, p, fields...)
    x, p = given_state(model, x), given_parameters(model, p)
    checked(@ccall library.symawe_evaluate(model::Ptr{Cvoid}, x::Ptr{Cdouble},
                                           p::Ptr{Cdouble})::Cint)
    return Dict(field => read_field(model, field) for field in fields)
end

function read_field(model, field)
    values = zeros(layout(model, field)[1:2])
    checked(@ccall library.symawe_read_field(model::Ptr{Cvoid}, field::Cstring,
                                             values::Ptr{Cdouble})::Cint)
    return values
end

"""
    rate(model, x, p)

The rate x' of the state.
"""
function rate(model::Model, x, p)
    names = filter(startswith("d."), fields(model))
    rates = evaluate(model, x, p, names...)
    return reduce(vcat, vec(rates[name]) for name in names)
end

struct SparseView
    n_rows::Cint
    n_columns::Cint
    column_start::Ptr{Cint}
    row::Ptr{Cint}
    value::Ptr{Cdouble}
end

function SparseArrays.SparseMatrixCSC(matrix::SparseView)
    one_based(from, n) = Int.(unsafe_wrap(Array, from, n)) .+ 1
    starts = one_based(matrix.column_start, matrix.n_columns + 1)
    n_entries = last(starts) - 1
    values = copy(unsafe_wrap(Array, matrix.value, n_entries))
    return SparseMatrixCSC(Int(matrix.n_rows), Int(matrix.n_columns), starts,
                           one_based(matrix.row, n_entries), values)
end

"""
    linearize(model, x, p)

The derivatives of the state's rate to the state and to the parameters, as sparse matrices.
"""
function linearize(model::Model, x, p)
    by_state, by_parameters = Ref{SparseView}(), Ref{SparseView}()
    x, p = given_state(model, x), given_parameters(model, p)
    GC.@preserve model begin
        checked(@ccall library.symawe_linearize(
            model::Ptr{Cvoid}, x::Ptr{Cdouble}, p::Ptr{Cdouble}, by_state::Ref{SparseView},
            by_parameters::Ref{SparseView})::Cint)
        return SparseMatrixCSC(by_state[]), SparseMatrixCSC(by_parameters[])
    end
end

"""
    find_trim(model, x_guess, p; tolerance=1e-6)

The state at rest near `x_guess` where every free point, pulley rope and body is in
equilibrium to within an acceleration of `tolerance` [m/s^2]; the tethers keep their
lengths.
"""
function find_trim(model::Model, x_guess, p; tolerance=1e-6)
    x = zeros(model.n_states)
    x_guess, p = given_state(model, x_guess), given_parameters(model, p)
    checked(@ccall library.symawe_find_trim(model::Ptr{Cvoid}, x_guess::Ptr{Cdouble},
                                            p::Ptr{Cdouble}, tolerance::Cdouble,
                                            x::Ptr{Cdouble})::Cint)
    return x
end

"""
    start!(model, x; abstol=1e-6, reltol=1e-6)

Begin a flight at the state `x`; the tolerances bound the local error of every state.
"""
function start!(model::Model, x; abstol=1e-6, reltol=1e-6)
    x = given_state(model, x)
    checked(@ccall library.symawe_start(model::Ptr{Cvoid}, x::Ptr{Cdouble}, abstol::Cdouble,
                                        reltol::Cdouble)::Cint)
    return model
end

"""
    step!(model, p, duration)

The state after `duration` [s] more, the parameters `p` held.
"""
step!(model::Model, p, duration) =
    vec(fly!(model, reshape(given_parameters(model, p), :, 1), duration))

"""
    fly!(model, parameters, duration)

The state after each further step of `duration` [s], a column each, step k with column k of
`parameters` held.
"""
function fly!(model::Model, parameters::AbstractMatrix, duration)
    n_steps = size(parameters, 2)
    p = doubles(parameters, (model.n_parameters, n_steps), "parameters")
    states = zeros(model.n_states, n_steps)
    checked(@ccall library.symawe_fly(model::Ptr{Cvoid}, n_steps::Cint, duration::Cdouble,
                                      p::Ptr{Cdouble}, states::Ptr{Cdouble})::Cint)
    return states
end

"""
    set_timed!(model, timed=true)

Count the CPU seconds of the flight's parts from here on, or no longer.
"""
function set_timed!(model::Model, timed=true)
    @ccall library.symawe_set_timed(model::Ptr{Cvoid}, timed::Cint)::Cvoid
    return model
end

struct Statistics
    rates::Clong
    jacobians::Clong
    factorizations::Clong
    steps::Clong
    rejected::Clong
    right_hand_side_seconds::Cdouble
    jacobian_seconds::Cdouble
    factorization_seconds::Cdouble
    solve_seconds::Cdouble
    circulation_seconds::Cdouble
    total_seconds::Cdouble
end

"""
    statistics(model)

Evaluations, steps and CPU seconds of the flight so far, by name.
"""
function statistics(model::Model)
    taken = @ccall library.symawe_flight_statistics(model::Ptr{Cvoid})::Statistics
    return NamedTuple(name => getfield(taken, name) for name in fieldnames(Statistics))
end

# ---- a wing alone ----

"""
    Wing(alpha, cl, cd, cm; settings=VortexSettings())

A wing of panels in a row by the Vortex-Step-Method, whose polars `cl`, `cd` and `cm`,
(panels, angles), are tabulated at the angles of attack `alpha` [rad].

[`solve!`](@ref) starts from what its field `circulation` [m^2/s] holds, at first zero, and
leaves its result there; a stalled wing may have several, and which one is found depends on
the first. It leaves the velocity [m/s] at each panel's control point in `induced_vel` and
the share of the panel's first section in its chord line in `chord_weight`.
"""
mutable struct Wing <: Handle
    handle::Ptr{Cvoid}
    circulation::Vector{Float64}
    induced_vel::Matrix{Float64}
    chord_weight::Vector{Float64}
    function Wing(alpha, cl, cd, cm; settings=VortexSettings())
        n_panels, n_angles = size(cl)
        polars = [doubles(table, (n_panels, n_angles), "polar values")
                  for table in (cl, cd, cm)]
        handle = @ccall library.symawe_build_wing(
            n_panels::Cint, n_angles::Cint,
            doubles(alpha, (n_angles,), "angles of attack")::Ptr{Cdouble},
            polars[1]::Ptr{Cdouble}, polars[2]::Ptr{Cdouble}, polars[3]::Ptr{Cdouble},
            Ref(settings.options)::Ref{VortexOptions})::Ptr{Cvoid}
        wing = new(checked(handle), zeros(n_panels), zeros(3, n_panels), zeros(n_panels))
        return finalizer(wing) do wing
            @ccall library.symawe_free_wing(wing::Ptr{Cvoid})::Cvoid
        end
    end
end

"""The section edges `le` and `te` as the library takes them, checked to fit the `wing`."""
function section_edges(wing, le, te)
    dims = (3, length(wing.circulation) + 1)
    return doubles(le, dims, "edge coordinates"), doubles(te, dims, "edge coordinates")
end

"""
    solve!(wing, le, te, inflow)

Solve the circulation in the flow of the section edges `le` and `te` [m], a column per
section, and the `inflow` [m/s], a column per panel.
"""
function solve!(wing::Wing, le, te, inflow)
    le, te = section_edges(wing, le, te)
    inflow = doubles(inflow, (3, length(wing.circulation)), "velocity components")
    checked(@ccall library.symawe_solve_wing(
        wing::Ptr{Cvoid}, le::Ptr{Cdouble}, te::Ptr{Cdouble}, inflow::Ptr{Cdouble},
        wing.circulation::Ptr{Cdouble}, wing.induced_vel::Ptr{Cdouble},
        wing.chord_weight::Ptr{Cdouble})::Cint)
    return wing.circulation
end

"""
    sensitivity(wing)

The derivative of `induced_vel` and `chord_weight` to `le`, `te` and `inflow` in the flow
last solved, each flattened column by column and stacked in this order.
"""
function sensitivity(wing::Wing)
    n_panels = length(wing.circulation)
    derivative = zeros(4 * n_panels, 9 * n_panels + 6)
    checked(@ccall library.symawe_wing_sensitivity(wing::Ptr{Cvoid},
                                                   derivative::Ptr{Cdouble})::Cint)
    return derivative
end

"""
    coefficients(wing, rho, reference_point, area; spanwise=(0, 1, 0))

The coefficients of lift, drag, side force and moment in the flow last solved, uniform and
of density `rho` [kg/m^3], on the reference `area` [m^2] and the largest chord, lift square
to the inflow and to `spanwise`.
"""
function coefficients(wing::Wing, rho, reference_point, area; spanwise=(0, 1, 0))
    found = zeros(6)
    checked(@ccall library.symawe_wing_coefficients(
        wing::Ptr{Cvoid}, rho::Cdouble,
        doubles(collect(reference_point), (3,), "coordinates")::Ptr{Cdouble}, area::Cdouble,
        doubles(collect(spanwise), (3,), "coordinates")::Ptr{Cdouble},
        found::Ptr{Cdouble})::Cint)
    return NamedTuple{(:cl, :cd, :cs, :cmx, :cmy, :cmz)}(found)
end

# ---- plots, drawn by the extension on MakieControlPlots ----

"""
    plot_kite(model, x, p; whole=false)

A figure of the system at the state `x` and parameters `p`: its lines by their tension, its
tubes and its wing's panels. A tether that a winch reels, which dwarfs the kite, is left out
unless `whole`. Needs `using MakieControlPlots`.
"""
function plot_kite end

"""
    plot_flight(model, parameters, states, duration; point=nothing)

A figure of the flight whose `states` [`fly!`](@ref) gave for these `parameters` and steps
of `duration` [s]: the path of the wing, or of the point of index `point`, its height, the
largest tension in each tether on a winch and the wing's angles of attack. A system without
a wing needs the `point`. Needs `using MakieControlPlots`.
"""
function plot_flight end

"""
    plot_circulation(wing, le, te)

A figure of the circulation and induced velocity last solved of a [`Wing`](@ref), along the
span of its section edges `le` and `te` [m]. Needs `using MakieControlPlots`.
"""
function plot_circulation end

end
