"""
Kite systems from awesIO structure documents, flown, linearized and put in balance by the
compiled library `symawe_casadi`.

Arrays hold one column per point, segment, panel or other component.
"""
module SymAWECasADi

using SparseArrays
using symawe_casadi_jll: libsymawe_casadi, libsymawe_casadi_path
import CommonSolve: step! # the one of SciML's solvers, so that both can be used together

export System, read_system, read_project, project_file, convert_settings, write_system,
    component_names, property_names, ends, tube_lines, add_mesh!, split_lines!,
    split_tubes!, remove_wing!, use_live_polars!, place!, load_laws, cmake_dir, schema_text
export Model, VortexSettings, fields, free_points, state, present_state, parameters, part,
    column_names, wing_columns
export evaluate, rate, linearize, find_equilibrium, steer, find_steady_state, Equilibrium,
    reposition, start!, step!, fly!, set_timed!, statistics
export rate!, jacobian!, jacobian_prototype, refresh!, holds_anything
export snapshot_aero!, solve_aero!, use_aero!
export check_run, segment_stretch_stats, simulate!, save_state, load_state, tube_mass
export TubeLaw, law_moment, law_map, tube_rigidities, tube_torsion_law, tube_bending_law,
    breukels_tip_force, breukels_collapse_deflection, create_plate_interpolations,
    frame_quaternion, frame_quaternion_xy
export check_live_polar
export FlightFailed, Log, keep_log!, save_log, load_log, save_flight, load_flight!

const library = libsymawe_casadi
const networks = joinpath(dirname(@__DIR__), "vsm", "data", "neuralfoil")

last_error() = unsafe_string(@ccall library.symawe_last_error()::Cstring)

"""The `result` of a call, or the library's message thrown where it says that it failed."""
checked(result::Integer) = result == -1 ? error(last_error()) : Int(result)
checked(result) = result == C_NULL ? error(last_error()) : result

"""A `text` that the library handed over, as a string."""
function taken(text)
    try
        return unsafe_string(checked(text))
    finally
        @ccall library.symawe_free_text(text::Ptr{UInt8})::Cvoid
    end
end

"""An object of the library, freed with its last reference here."""
abstract type Handle end
Base.unsafe_convert(::Type{Ptr{Cvoid}}, object::Handle) = object.handle

"""
    load_laws(path)

Let the structure documents read from now on name the laws of the library at `path`, one
built as `examples/own_laws` is: a winch's under `model` of its `dynamics`, a line's as the
`law` of its material, a tube's as its `model`, a rigid wing's as its `aero_mode`, that of
a wing's panels as the `panel_law` of that.
"""
function load_laws(path)
    laws = Base.Libc.Libdl.dlsym(Base.Libc.Libdl.dlopen(path), :symawe_laws)
    checked(@ccall library.symawe_add_laws(laws::Ptr{Cvoid})::Cint)
    return nothing
end

"""
    cmake_dir()

The folder of the CMake package that a library of laws of one's own is built with:
`cmake -Dsymawe_casadi_DIR=<folder>` lets its `find_package(symawe_casadi)` find it.
"""
cmake_dir() =
    joinpath(dirname(dirname(libsymawe_casadi_path)), "share", "symawe_casadi", "cmake")

"""
    schema_text(name)

The YAML text of a definition of the documents, as the library is built with it:
`"structure_schema"`, awesIO's own, `"structure_columns"`, the columns read beyond that one,
or `"settings_schema"`.
"""
schema_text(name) =
    unsafe_string(checked(@ccall library.symawe_definition(name::Cstring)::Cstring))

include("components.jl")
include("plots.jl")

"""`array` as doubles, refused unless it has the `shape`."""
function doubles(array, shape, what)
    size(array) == shape ||
        throw(DimensionMismatch("expected $(join(shape, " by ")) $what, not " *
                                join(size(array), " by ")))
    return convert(Array{Float64}, array)
end

# ---- kite systems ----

"""
    System(structure, settings; conditions=nothing, strict=true)

The kite system of the YAML text `structure`, as the YAML text `settings` starts it.

A text that is not as `schema/` defines it is refused with all that is wrong. Unless
`strict`, a column of the structure that is not defined there changes nothing and is
written back.

`conditions`, a JSON or YAML text, may give the wind (`wind_ground`, `wind_field`,
`profile_law`, `h_ref`, `alpha`, `z0`, `rho_0`, `g`), the brakes of the winches
(`winch_brake`), the aerodynamic mesh of the wing or a list of one for each wing (`mesh`),
how the wings' loads are found (`aero_mode`) and what their motion adds (`unsteady`). The
`wind_field` is `profile`, the ground wind along the height profile, or `per_point`, a wind
of each point's own.

The `points`, `segments`, `pulleys`, `tethers`, `winches`, `bodies`, `tubes`, `stations` and
`flaps` of a system are properties of it, by index or name, and so are its `environment`,
its `wings` and the first of them, its `wing`, `nothing` where there is none. Their numbers
are those that a model is built from, and of `model.system` those of the model:
`system.segments["kcu"].diameter` reads and sets one, `system.points[1].pos[3]` an element
of an array.
"""
mutable struct System <: Handle
    handle::Ptr{Cvoid}
    version::Int
    function System(structure, settings; conditions=nothing, strict=true)
        handle = @ccall library.symawe_read_system(
            structure::Cstring, settings::Cstring,
            something(conditions, "")::Cstring, strict::Cint)::Ptr{Cvoid}
        return finalizer(new(checked(handle), 0)) do system
            @ccall library.symawe_free_system(system::Ptr{Cvoid})::Cvoid
        end
    end
end

version(system::System) = getfield(system, :version)
Base.getproperty(system::System, name::Symbol) = component_property(system, name)
Base.propertynames(::System) = (KINDS..., :environment, :wings, :wing)

"""
    read_system(structure, settings; conditions=nothing, strict=true, aero_geometry=nothing,
                vsm_settings=nothing)

The [`System`](@ref) of the files at these paths, with the aerodynamic mesh of the last two
([`add_mesh!`](@ref)) if the conditions give none.
"""
function read_system(structure, settings; conditions=nothing, strict=true,
                     aero_geometry=nothing, vsm_settings=nothing)
    conditions = isnothing(conditions) ? nothing : read(conditions, String)
    system = System(read(structure, String), read(settings, String); conditions, strict)
    isnothing(aero_geometry) && isnothing(vsm_settings) && return system
    return add_mesh!(system; aero_geometry, vsm_settings)
end

"""
    add_mesh!(system; aero_geometry=nothing, vsm_settings=nothing)

Give the wing its aerodynamic mesh from files, unless it has one or flies without panels.

`aero_geometry` is an awesIO aerodynamic geometry or an .obj file, by default the one the
settings name; `vsm_settings` a VortexStepMethod settings file, whose first wing says how
panels are laid. An .obj file also gives a rigid wing the centre and inertia of its mass
where the structure does not.
"""
function add_mesh!(system::System; aero_geometry=nothing, vsm_settings=nothing)
    setfield!(system, :version, version(system) + 1)
    checked(@ccall library.symawe_add_mesh(
        system::Ptr{Cvoid}, something(aero_geometry, "")::Cstring,
        something(vsm_settings, "")::Cstring, networks::Cstring)::Cint)
    return system
end

"""
    add_mesh!(system, project)

Give the wing its aerodynamic mesh from the `aero_geometry` and `vsm_settings` that the
project file `project` names, if any.
"""
function add_mesh!(system::System, project)
    setfield!(system, :version, version(system) + 1)
    checked(@ccall library.symawe_add_project_mesh(
        system::Ptr{Cvoid}, project::Cstring, networks::Cstring)::Cint)
    return system
end

"""
    tube_mass(radius, len; areal_density)

Mass [kg] of the fabric of an inflated tube of a `radius` and length `len` [m], of
`areal_density` [kg/m²], to give to the bodies at its ends, as in SymbolicAWEModels.jl.
"""
function tube_mass(radius, len; areal_density)
    mass = @ccall library.symawe_tube_mass(radius::Cdouble, len::Cdouble,
                                           areal_density::Cdouble)::Cdouble
    return mass < 0 ? error(last_error()) : mass
end

"""
    TubeLaw

How one mode of an inflated tube, its torsion or its bending, resists its strain [1/m]: with
the `rigidity` [N m²] as it begins to deform, softening up to a moment of the `limit` [N m]
as its `softening` says: `:none`, `:arctangent`, which passes the limit by π/2,
`:exponential`, or `:power`, linear up to the moment `knee`, from where its lack to the
limit decays with the `exponent`, at first at `knee_slope` over the curvature of the knee.
Called with a strain it gives the rigidity there, the moment over the strain;
[`law_moment`](@ref) gives the moment and [`law_map`](@ref) the law as a document takes it.
"""
struct TubeLaw
    rigidity::Float64
    kind::Cint
    limit::Float64
    knee::Float64
    exponent::Float64
    knee_slope::Float64
end

const SOFTENINGS = (:none, :arctangent, :exponential, :power)

Base.getproperty(law::TubeLaw, name::Symbol) =
    name === :softening ? SOFTENINGS[getfield(law, :kind) + 1] : getfield(law, name)
Base.propertynames(::TubeLaw) =
    (:rigidity, :softening, :limit, :knee, :exponent, :knee_slope)

"""
    law_moment(law::TubeLaw, strain)

The moment [N m] of the mode at a `strain` [1/m], or at each of an array of them.
"""
function law_moment(law::TubeLaw, strain::AbstractArray)
    strains, moments = convert(Array{Float64}, strain), similar(strain, Float64)
    checked(@ccall library.symawe_tube_law_moment(Ref(law)::Ptr{TubeLaw},
        length(strains)::Cint, strains::Ptr{Cdouble}, moments::Ptr{Cdouble})::Cint)
    return moments
end
law_moment(law::TubeLaw, strain::Real) = only(law_moment(law, [strain]))

(law::TubeLaw)(strain::Real) =
    iszero(strain) ? law.rigidity : law_moment(law, strain) / strain

"""
    law_map(law::TubeLaw)

The `law` as the `torsion_law` or `bending_law` of a tube in a structure document takes it.
"""
law_map(law::TubeLaw) = Dict("softening" => string(law.softening), "limit" => law.limit,
    "knee" => law.knee, "exponent" => law.exponent, "knee_slope" => law.knee_slope)

"""The constants C1 to C19 of Breukels' fits, from the `parameters` of a tube's material
or as they are; a null pointer where there are none."""
breukels_constants(::Nothing) = Ptr{Cdouble}(C_NULL)
breukels_constants(constants::NamedTuple) =
    breukels_constants([constants[Symbol(:C, k)] for k in 1:19])
breukels_constants(constants::AbstractDict) = breukels_constants(
    [get(() -> constants[Symbol(:C, k)], constants, "C$k") for k in 1:19])
breukels_constants(constants) = doubles(collect(constants), (19,), "constants of the fits")

not_given(number) = something(number, NaN)

"""
    tube_rigidities(radius, pressure, constants; membrane_stiffness=nothing)

The rigidities `EA`, `GA` [N], `GJ` and `EI` [N m²] of an inflated tube of a `radius` [m] at
a `pressure` [Pa] as it begins to deform, as a tube of a structure document has them: by
Breukels' fits with their `constants`, the `parameters` of the tube's material, or, with a
`membrane_stiffness` [N/m], by that of its fabric, and in torsion by the fits.
"""
function tube_rigidities(radius, pressure, constants; membrane_stiffness=nothing)
    rigidities = zeros(4)
    checked(@ccall library.symawe_tube_stiffness(radius::Cdouble, pressure::Cdouble,
        breukels_constants(constants)::Ptr{Cdouble}, not_given(membrane_stiffness)::Cdouble,
        rigidities::Ptr{Cdouble})::Cint)
    return NamedTuple{(:EA, :GA, :GJ, :EI)}(rigidities)
end

function tube_law(name, is_torsion, radius, pressure, constants, membrane_stiffness)
    law = Ref{TubeLaw}()
    checked(@ccall library.symawe_tube_law(string(name)::Cstring, is_torsion::Cint,
        radius::Cdouble, pressure::Cdouble, breukels_constants(constants)::Ptr{Cdouble},
        not_given(membrane_stiffness)::Cdouble, law::Ptr{TubeLaw})::Cint)
    return law[]
end

"""
    tube_torsion_law(radius, pressure, constants; law="breukels")

How the torsion of such a tube softens, as the `torsion_law` `law` of a structure document
has it: `breukels` or `linear`.
"""
tube_torsion_law(radius, pressure, constants; law="breukels") =
    tube_law(law, true, radius, pressure, constants, nothing)

"""
    tube_bending_law(radius, pressure, constants=nothing; law="breukels",
                     membrane_stiffness=nothing)

How the bending of such a tube softens, as the `bending_law` `law` of a structure document
has it: `breukels`, a power law from half the collapse moment of Breukels' cantilever to
that, `saturating`, the curve of that cantilever itself, `comer_levy`, the power law nearest
to the wrinkled section of Comer and Levy, or `linear`. With a `membrane_stiffness` [N/m]
the tube bends at first by its fabric, and `comer_levy` needs no `constants`.
"""
tube_bending_law(radius, pressure, constants=nothing; law="breukels",
                 membrane_stiffness=nothing) =
    tube_law(law, false, radius, pressure, constants, membrane_stiffness)

"""
    breukels_tip_force(deflection, radius, pressure, constants)

The tip force [N] of Breukels' cantilever of 1 m of such a tube at the `deflection` [m] of
its tip, or at each of an array of them.
"""
function breukels_tip_force(deflection::AbstractArray, radius, pressure, constants)
    deflections, forces = convert(Array{Float64}, deflection), similar(deflection, Float64)
    checked(@ccall library.symawe_breukels_tip_force(radius::Cdouble, pressure::Cdouble,
        breukels_constants(constants)::Ptr{Cdouble}, length(deflections)::Cint,
        deflections::Ptr{Cdouble}, forces::Ptr{Cdouble})::Cint)
    return forces
end
breukels_tip_force(deflection::Real, radius, pressure, constants) =
    only(breukels_tip_force([deflection], radius, pressure, constants))

"""
    breukels_collapse_deflection(radius, pressure, constants)

The deflection [m] of its tip at which that cantilever collapses.
"""
function breukels_collapse_deflection(radius, pressure, constants)
    collapse = @ccall library.symawe_breukels_collapse(radius::Cdouble, pressure::Cdouble,
        breukels_constants(constants)::Ptr{Cdouble})::Cdouble
    return collapse == -1 ? error(last_error()) : collapse
end

"""
    create_plate_interpolations(alpha_cl, cl, cd; alpha_cd=alpha_cl)

The lift and the drag coefficient of the flat plates of a wing with this `plate_polar`,
lists of `cl` over the angles `alpha_cl` [deg] and of `cd` over `alpha_cd`: two functions of
an angle of attack [deg], the splines through the lists as that wing has them, level beyond
the angles that both lists have.
"""
function create_plate_interpolations(alpha_cl, cl, cd; alpha_cd=alpha_cl)
    polar = json((; alpha_cl=collect(alpha_cl), cl=collect(cl),
                  alpha_cd=collect(alpha_cd), cd=collect(cd)))
    function coefficients(alpha)
        found_cl, found_cd = Ref(0.0), Ref(0.0)
        checked(@ccall library.symawe_plate_polar(polar::Cstring, 1::Cint,
            Ref(Float64(alpha))::Ptr{Cdouble}, found_cl::Ptr{Cdouble},
            found_cd::Ptr{Cdouble})::Cint)
        return found_cl[], found_cd[]
    end
    return alpha -> coefficients(alpha)[1], alpha -> coefficients(alpha)[2]
end

"""
    frame_quaternion(x_dir, ref; ref_is_y=false)

The rotation, as a quaternion scalar first, of the frame whose x axis is along `x_dir` and
whose z axis is along the part of `ref` square to it: the `Q_b_to_w` of a body that lies
along a line. With `ref_is_y` the reference is that of the y axis.
"""
function frame_quaternion(x_dir, ref; ref_is_y=false)
    quat = zeros(4)
    checked(@ccall library.symawe_frame_quaternion(
        doubles(collect(x_dir), (3,), "numbers of a direction")::Ptr{Cdouble},
        doubles(collect(ref), (3,), "numbers of a direction")::Ptr{Cdouble}, ref_is_y::Cint,
        quat::Ptr{Cdouble})::Cint)
    return quat
end

"""
    frame_quaternion_xy(x_dir, y_ref)

[`frame_quaternion`](@ref) with the y axis along the part of `y_ref` square to `x_dir`.
"""
frame_quaternion_xy(x_dir, y_ref) = frame_quaternion(x_dir, y_ref; ref_is_y=true)

"""
    project_file(project, entry)

The path of the file that the project file `project` names under `system` `entry`, such as
"vsm_settings", relative to itself.
"""
function project_file(project, entry)
    text = read(project, String)
    name = try
        taken(@ccall library.symawe_project_file(text::Cstring, entry::Cstring)::Ptr{UInt8})
    catch problem
        error("$project: $(problem.msg)")
    end
    return joinpath(dirname(project), name)
end

"""
    convert_settings(settings, structure; tape=nothing)
    convert_settings(settings, structure, new_settings, new_structure; tape=nothing)

The texts `settings` and `structure` of the settings and of the structure document that this
library reads, from those of a settings file of KiteUtils.jl and of a structure document,
with `told`, a pair `(section, key) => what` for each key that was moved or dropped; or,
from the paths of the two files, the two new ones written and `told`.

What the settings say of the structure goes into the cells it leaves empty: the kite's
mass, spread over the points of a wing that has no mass of its own, the drag coefficient
and damping of its lines, the drum and drive of its winches, the polar of a wing of flat
plates. `tape` is the name of the segment that sets the depower and its lengths [m] at 0 %
and at 100 %.
"""
function convert_settings(settings, structure; tape=nothing)
    name, released, pulled = something(tape, (nothing, 0.0, 0.0))
    texts = [Ref(Ptr{UInt8}(C_NULL)) for _ in 1:3]
    checked(@ccall library.symawe_convert_settings(
        settings::Cstring, structure::Cstring,
        (isnothing(name) ? C_NULL : String(name))::Ptr{UInt8},
        Float64[released, pulled]::Ptr{Cdouble}, texts[1]::Ptr{Ptr{UInt8}},
        texts[2]::Ptr{Ptr{UInt8}}, texts[3]::Ptr{Ptr{UInt8}})::Cint)
    new_settings, new_structure, lines = (taken(text[]) for text in texts)
    told = map(eachline(IOBuffer(lines))) do line
        key, what = split(line, ": "; limit=2)
        return Tuple(String.(split(key, " "; limit=2))) => String(what)
    end
    return (; settings=new_settings, structure=new_structure, told)
end

function convert_settings(settings, structure, new_settings, new_structure; tape=nothing)
    new = convert_settings(read(settings, String), read(structure, String); tape)
    write(new_settings, new.settings)
    write(new_structure, new.structure)
    return new.told
end

"""
    read_project(project; conditions=nothing)

The [`System`](@ref) of the `structural_geometry` and `sim_settings` that a project file
names, with the `conditions` at a path and, if these give no aerodynamic mesh, that of the
`aero_geometry` and `vsm_settings` it names, if any.
"""
function read_project(project; conditions=nothing)
    system = read_system(project_file(project, "structural_geometry"),
                         project_file(project, "sim_settings"); conditions)
    return add_mesh!(system, project)
end

"""
    write_system(path, system, name)

Write the `system` as it is placed, as the structure document `name`, with all that others
put in the one it was read from.
"""
function write_system(path, system::System, name)
    write(path, taken(@ccall library.symawe_write_system(system::Ptr{Cvoid},
                                                         name::Cstring)::Ptr{UInt8}))
    return path
end

"""
    component_names(system, kind)

The names of the components of a `kind`, in order: "points", "segments", "pulleys",
"tethers", "winches", "bodies", "tubes", "stations", "flaps" or "wing".
"""
function component_names(system::Handle, kind)
    name(k) =
        @ccall library.symawe_name(system::Ptr{Cvoid}, kind::Cstring, k::Cint)::Cstring
    return [unsafe_string(checked(name(k))) for k in 0:count_of(system, kind)-1]
end

"""
    ends(system, kind)

The indices of the two points that each of the "segments" joins, or of the two bodies of
each of the "tubes", a column each.
"""
function ends(system::Handle, kind)
    joined = zeros(Cint, 2, count_of(system, kind))
    for index in axes(joined, 2)
        checked(@ccall library.symawe_ends(system::Ptr{Cvoid}, kind::Cstring,
                                           (index - 1)::Cint,
                                           view(joined, :, index)::Ptr{Cint})::Cint)
    end
    return Int.(joined) .+ 1
end

"""
    tube_lines(system, body_pos, body_quat; parts=12)

The centre line of every tube of a system whose bodies are at `body_pos` [m] and
`body_quat`, a column per body: where a point riding the tube is at each of `parts` equal
parts of its chord, their ends included, 3 by `parts + 1` by the number of tubes.
"""
function tube_lines(system::Handle, body_pos, body_quat; parts=12)
    n_bodies = count_of(system, "bodies")
    places = zeros(3, parts + 1, count_of(system, "tubes"))
    checked(@ccall library.symawe_tube_lines(
        system::Ptr{Cvoid}, doubles(body_pos, (3, n_bodies), "positions")::Ptr{Cdouble},
        doubles(body_quat, (4, n_bodies), "quaternions")::Ptr{Cdouble}, parts::Cint,
        places::Ptr{Cdouble})::Cint)
    return places
end

"""
    split_lines!(system, n_parts)

Split every line that carries drag and runs over no pulley into `n_parts` segments, as stiff
and as heavy together as the line.
"""
function split_lines!(system::System, n_parts)
    setfield!(system, :version, version(system) + 1)
    checked(@ccall library.symawe_split_lines(system::Ptr{Cvoid}, n_parts::Cint)::Cint)
    return system
end

"""
    split_tubes!(system, n_parts)

Split every tube into `n_parts` elements of equal length, joined by new bodies that each
have `1/n_parts` of the mean mass of the tube's end bodies.
"""
function split_tubes!(system::System, n_parts)
    setfield!(system, :version, version(system) + 1)
    checked(@ccall library.symawe_split_tubes(system::Ptr{Cvoid}, n_parts::Cint)::Cint)
    return system
end

"""
    remove_wing!(system)

Take the wing's frame and aerodynamics off, leaving its points and lines.
"""
function remove_wing!(system::System)
    setfield!(system, :version, version(system) + 1)
    checked(@ccall library.symawe_remove_wing(system::Ptr{Cvoid})::Cint)
    return system
end

"""
    use_live_polars!(system; model_size="xlarge")

Fly the wings of `aero_mode` pressure by polars and pressures that NeuralFoil's network of
`model_size`, "xxsmall" to "xxxlarge", gives as their ribs bend, in place of their meshes'
tables.
"""
function use_live_polars!(system::System; model_size="xlarge")
    setfield!(system, :version, version(system) + 1)
    checked(@ccall library.symawe_use_live_polars(system::Ptr{Cvoid}, networks::Cstring,
                                                  model_size::Cstring)::Cint)
    return system
end

"""The `transforms`, named tuples or dictionaries, as the text the library reads."""
transform_text(transforms) = """{"transforms": [$(join(map(json, transforms), ", "))]}"""
json(value::Union{NamedTuple,AbstractDict}) =
    "{" * join(("\"$name\": $(json(item))" for (name, item) in pairs(value)), ", ") * "}"
json(value::Union{AbstractVector,Tuple}) = "[" * join(map(json, value), ", ") * "]"
json(value::Real) = string(value)
json(value) = repr(string(value))

"""
    place!(system, transforms...)

Turn the system about its base to where the `transforms` put it.

A transform is a named tuple or dictionary, angles in degrees: the `elevation` and `azimuth`
of what it turns, seen from its base, and the `heading` of its nose. It may give a `name`;
its `base_point`, else the one the wing flies about, with the `base_pos` [m] it is moved to,
or `base_transform`, whose object is the base; what it turns, a `rot_point` or a `body`,
else the wing; and the `points` and `bodies` that turn along, else all but the fixed points.
"""
function place!(system::System, transforms...)
    text = transform_text(transforms)
    checked(@ccall library.symawe_place(system::Ptr{Cvoid}, text::Cstring)::Cint)
    return system
end

# ---- models ----

struct VortexOptions
    relaxation::Cdouble
    rtol::Cdouble
    max_iterations::Cint
    core_fraction::Cdouble
    loop::Cint
    viscosity::Cdouble
    elliptic_start::Cint
    lifting_line::Cint
    correct_aoa::Cint
    smallest_circulation::Cdouble
    patience::Cint
    improvement::Cdouble
    anderson_depth::Cint
    anderson_mixing::Cdouble
    anderson_falls_back::Cint
    newton_iterations::Cint
    pseudo_time_step::Cdouble
    newton_falls_back::Cint
    atol::Cdouble
    from_last::Cint
    leg_force::Cint
    span_friction::Cdouble
end

"""
    VortexSettings(system=nothing; wing=nothing, settings...)

How a wing's circulation is solved. `relaxation` is the factor of each update of the relaxed
loop, 0 for 0.8 of the largest that is stable in attached flow, `rtol` the unrelaxed change
to stop at over the largest circulation or `smallest_circulation` [m^2/s], `max_iterations`
those allowed and `core_fraction` the core radius of a bound vortex over its length. `loop`
is 0 for relaxed fixed-point iteration, 1 for the same accelerated (Anderson, mixing
`anderson_depth` updates and taking the share `anderson_mixing` of that) and 2 for Newton's
method (of `newton_iterations` and a `pseudo_time_step` where it stalls, which may also stop
at a change of `atol` [m^2/s] on top of `rtol`), both with a relaxation of 0.03 as in
VortexStepMethod.jl; with `anderson_falls_back` or `newton_falls_back` the relaxed loop
follows where they fail, and a relaxed loop that fails runs once more with half the
relaxation or the stable one. What a loop finds counts only where every panel induces less
than the inflow it meets. A loop stops where the change has
not fallen by the share `improvement` in `patience` iterations, 0 for never. `viscosity` is
the factor of the artificial viscosity along the span where a panel is past stall, 0 for
none. A solve starts from the circulation of the last one unless `from_last` is 0, and with
`elliptic_start` one from no circulation starts from an elliptic one. With `lifting_line`
the panels see the flow at their aerodynamic centres, of the trailed vortices alone, and
with `correct_aoa` the forces turn by the angle of attack at the aerodynamic centres, in the
flow of the curved bound vortex as well. With `leg_force` the vortices' legs from the bound
vortex to the trailing edge carry their force, and in air of the dynamic viscosity
`span_friction` [Pa s], unless that is 0, the flow along the span adds to the friction of
the panels. What is not given takes the library's default, or with a `system` what the
`solver_settings` of the VortexStepMethod settings of its wing `wing`, from 1, say: without
one, of the first wing that has a mesh.
"""
struct VortexSettings
    options::VortexOptions
    function VortexSettings(system=nothing; wing=nothing, given...)
        defaults = isnothing(system) ?
            (@ccall library.symawe_default_vortex_settings()::VortexOptions) :
            @ccall library.symawe_vortex_settings_of(system::Ptr{Cvoid},
                (isnothing(wing) ? -1 : wing - 1)::Cint)::VortexOptions
        names = fieldnames(VortexOptions)
        issubset(keys(given), names) || throw(ArgumentError("the settings are $names"))
        return new(VortexOptions((get(given, n, getfield(defaults, n)) for n in names)...))
    end
end

"""
    Model(system; vortex=nothing)

The model x' = f(x, p) of a [`System`](@ref), which later changes of the system do not
reach.

With [`VortexSettings`](@ref) as `vortex`, one for all wings or a vector of one for each
wing of the system in turn, the wings' circulation is solved wherever the model is evaluated
and at the start of every step; without, the parameters `p.induced_vel`, `p.chord_weight`,
`p.induced_gap` and `p.leg_force` give its effect.

The model's quantities are [`fields`](@ref) by name: `x.*` make up the state, `p.*` the
parameters, `c.*` further constants and `d.*` the state's rate. A model is used by one task
at a time; give each its own `copy`.

A model has numbers of its own: the state its flight is at, its parameters and constants.
They are read and changed where they are through its `system`, as in
`model.system.segments[1].unit_stiffness = 5e4`, which the next step goes by. Wherever a
state `x` or parameters `p` are taken, `nothing` stands for the model's own; others that are
given leave the model's own alone.

`model.flight_time` is the time [s] of its flight since [`start!`](@ref) and `model.log` the
[`Log`](@ref) it keeps. A flight of several steps that fails throws [`FlightFailed`](@ref).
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

function Model(system::System; vortex=nothing, aero_solve=:now)
    each = isnothing(vortex) ? () : vortex isa VortexSettings ? (vortex,) : vortex
    options = VortexOptions[one.options for one in each]
    model = Model(@ccall library.symawe_build_model(system::Ptr{Cvoid},
        options::Ptr{VortexOptions}, length(options)::Cint)::Ptr{Cvoid})
    model.aero_solve = aero_solve
    return model
end

const AERO_SOLVES = (:now, :lagged, :threaded)

function Base.getproperty(model::Model, name::Symbol)
    name === :system && return ModelSystem(model)
    name === :run && return RunSettings(model)
    name === :aero_solve &&
        return AERO_SOLVES[1 + @ccall library.symawe_aero_solve_of(model::Ptr{Cvoid})::Cint]
    name === :log && return Log(model)
    name === :flight_time &&
        return @ccall library.symawe_flight_time(model::Ptr{Cvoid})::Cdouble
    return getfield(model, name)
end
Base.propertynames(::Model) =
    (:system, :run, :aero_solve, :log, :flight_time, :n_states, :n_parameters)

function Base.setproperty!(model::Model, name::Symbol, value)
    name === :aero_solve || return setfield!(model, name, value)
    when = findfirst(==(Symbol(value)), AERO_SOLVES)
    isnothing(when) && throw(ArgumentError("aero_solve is one of $AERO_SOLVES"))
    checked(@ccall library.symawe_set_aero_solve(model::Ptr{Cvoid}, (when - 1)::Cint)::Cint)
    return value
end

Base.unsafe_convert(::Type{Ptr{Cvoid}}, system::ModelSystem) =
    @ccall library.symawe_model_system(getfield(system, :model)::Ptr{Cvoid})::Ptr{Cvoid}

Base.copy(model::Model) =
    Model(@ccall library.symawe_copy_model(model::Ptr{Cvoid})::Ptr{Cvoid})

"""
How a [`Model`](@ref) is flown, as `model.run` has it from the settings until it is changed:
the tolerances `abs_tol` and `rel_tol` of every state, the steps per second `sample_freq`
[Hz] and the time `sim_time` [s] of a simulation.

The steps from the next on are those of the `solver`: `:BDF`, backward differentiation
formulas of order one to five, `:Rodas5P`, a Rosenbrock method of order five, or `:Euler`,
implicit Euler steps of `fixed_step` [s] that hardly damp motions slower than 4 Hz, for
flights that are watched live. The tolerances bound the error of a step of Rodas5P, and a
tenth of them that of BDF; Euler steps go by none.

A step solves what it holds of the wing's aerodynamics where it is the first of its flight
or `aero_interval` steps after the last that did, 0 for never again; others go by that last
solve. So does, with `aero_keep_last` not 0, a step whose solve fails, with a warning once a
flight. From a mean apparent wind of `min_wind` [m/s] on a wing has all of its wake, below
half of it none, and no forces where it holds them, and in between a share that rises
smoothly.
"""
struct RunSettings
    model::Model
end

const RUN_SETTINGS = (:abs_tol, :rel_tol, :sample_freq, :sim_time, :aero_interval,
                      :aero_keep_last, :min_wind, :solver, :fixed_step)
const SOLVERS = (:BDF, :Rodas5P, :Euler)
Base.propertynames(::RunSettings) = RUN_SETTINGS

function run_setting(run, name)
    index = findfirst(==(name), RUN_SETTINGS)
    isnothing(index) && throw(ArgumentError("the run settings are $RUN_SETTINGS"))
    numbers = @ccall library.symawe_run(getfield(run, :model)::Ptr{Cvoid})::Ptr{Cdouble}
    return numbers, index
end

function solver_number(name)
    index = findfirst(==(Symbol(name)), SOLVERS)
    isnothing(index) && throw(ArgumentError("solver is one of $SOLVERS"))
    return index - 1
end

function Base.getproperty(run::RunSettings, name::Symbol)
    model = getfield(run, :model)
    number = GC.@preserve model unsafe_load(run_setting(run, name)...)
    return name === :solver ? SOLVERS[1+Int(number)] : number
end

function Base.setproperty!(run::RunSettings, name::Symbol, value)
    numbers, index = run_setting(run, name)
    number = name === :solver ? solver_number(value) : value
    model = getfield(run, :model)
    GC.@preserve model unsafe_store!(numbers, number, index)
    return value
end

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
    part(model, vector, field)

The columns of the `field` `x.*` in the state, or `p.*` in the parameters, `vector`; what is
written to them is written to the vector.
"""
function part(model::Model, vector, field)
    rows, columns, offset = layout(model, field)
    offset < 0 && throw(KeyError(field))
    return reshape(view(vector, offset+1:offset+rows*columns), rows, columns)
end

"""
    part(model, vector, field, name)

The one column of the component `name`.
"""
function part(model::Model, vector, field, name)
    column = findfirst(==(name), column_names(model, field))
    isnothing(column) && throw(KeyError(name))
    return view(part(model, vector, field), :, column)
end

"""
    column_names(model, field)

The names of the components that the columns of a `field` belong to, in order.
"""
function column_names(model::Model, field)
    name(k) = @ccall library.symawe_column_name(model::Ptr{Cvoid}, field::Cstring,
                                                k::Cint)::Cstring
    return [unsafe_string(checked(name(k))) for k in 0:layout(model, field)[2]-1]
end

"""
    wing_columns(model, wing, part)

The columns that the wing number `wing` has in the fields of a `part` of all wings, which
hold those of one wing after the other: `"panels"`, `"sections"`, the edges between and
beside the panels, `"struts"` or `"pairs"`, of a panel and a point that its surface loads.
"""
function wing_columns(model::Model, wing, part)
    first = Ref{Cint}()
    count = checked(@ccall library.symawe_wing_columns(
        model::Ptr{Cvoid}, (wing - 1)::Cint, part::Cstring, first::Ref{Cint})::Cint)
    return first[]+1:first[]+count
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

The state of the system as given but for the `parts` given by name, such as `vel`; one
number fills its part.
"""
function state(model::Model; parts...)
    x = zeros(model.n_states)
    checked(@ccall library.symawe_initial_state(model::Ptr{Cvoid}, x::Ptr{Cdouble})::Cint)
    return with_parts(model, x, "x.", parts)
end

"""
    present_state(model)

The state that the model's flight is at.
"""
function present_state(model::Model)
    x = zeros(model.n_states)
    checked(@ccall library.symawe_present_state(model::Ptr{Cvoid}, x::Ptr{Cdouble})::Cint)
    return x
end

"""
    parameters(model; parts...)

The parameters that the model now has but for the `parts` given by name, such as `torque`;
one number fills its part.
"""
function parameters(model::Model; parts...)
    p = zeros(model.n_parameters)
    checked(@ccall library.symawe_parameters(model::Ptr{Cvoid}, p::Ptr{Cdouble})::Cint)
    return with_parts(model, p, "p.", parts)
end

given_state(model, x) = doubles(x, (model.n_states,), "states")
given_state(model, ::Nothing) = present_state(model)
given_parameters(model, p) = doubles(p, (model.n_parameters,), "parameters")
given_parameters(model, ::Nothing) = parameters(model)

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

one_based(from, n) = Int.(unsafe_wrap(Array, from, n)) .+ 1

function SparseArrays.SparseMatrixCSC(matrix::SparseView)
    starts = one_based(matrix.column_start, matrix.n_columns + 1)
    n_entries = last(starts) - 1
    values = copy(unsafe_wrap(Array, matrix.value, n_entries))
    return SparseMatrixCSC(Int(matrix.n_rows), Int(matrix.n_columns), starts,
                           one_based(matrix.row, n_entries), values)
end

"""
    linearize(model, x, p, fields...)

The derivatives of the `fields`, their numbers one after the other, or else of the state's
rate, to the state and to the parameters, as sparse matrices.
"""
function linearize(model::Model, x, p, fields...)
    names = collect(String, fields)
    by_state, by_parameters = Ref{SparseView}(), Ref{SparseView}()
    x, p = given_state(model, x), given_parameters(model, p)
    GC.@preserve model begin
        checked(@ccall library.symawe_linearize(
            model::Ptr{Cvoid}, x::Ptr{Cdouble}, p::Ptr{Cdouble}, names::Ptr{Cstring},
            length(names)::Cint, by_state::Ref{SparseView},
            by_parameters::Ref{SparseView})::Cint)
        return SparseMatrixCSC(by_state[]), SparseMatrixCSC(by_parameters[])
    end
end

"""
    rate!(dx, model, x; solved=false)

Fill `dx` with the rate of the state at `x` with the model's own parameters, for a solver of
others. What the model holds over a step, the wing's circulation above all, is `solved` at
every call, or stays as [`refresh!`](@ref) last found it; then nothing is allocated.
"""
function rate!(dx::Vector{Float64}, model::Model, x::Vector{Float64}; solved=false)
    length(dx) == length(x) == model.n_states || throw(DimensionMismatch("states"))
    checked(@ccall library.symawe_rate(model::Ptr{Cvoid}, x::Ptr{Cdouble}, solved::Cint,
                                       dx::Ptr{Cdouble})::Cint)
    return dx
end

"""
    refresh!(model, x)

Find what the model holds over a step anew, at the state `x`.
"""
function refresh!(model::Model, x)
    checked(@ccall library.symawe_refresh(model::Ptr{Cvoid},
                                          given_state(model, x)::Ptr{Cdouble})::Cint)
    return model
end

"""
    snapshot_aero!(model)

Take the state the flight is at and the model's own numbers as what [`solve_aero!`](@ref)
starts from.
"""
function snapshot_aero!(model::Model)
    checked(@ccall library.symawe_snapshot_aero(model::Ptr{Cvoid})::Cint)
    return model
end

"""
    solve_aero!(model)

What a step holds of the wing's aerodynamics, solved at the snapshot. It works in memory of
its own, so another thread may call it while the model flies on.
"""
function solve_aero!(model::Model)
    solved = zeros(@ccall library.symawe_n_solved(model::Ptr{Cvoid})::Cint)
    checked(@ccall library.symawe_solve_aero(model::Ptr{Cvoid}, solved::Ptr{Cdouble})::Cint)
    return solved
end

"""
    use_aero!(model, solved)

Let the next step go by what [`solve_aero!`](@ref) gave in place of a solve of its own.
"""
function use_aero!(model::Model, solved)
    n_solved = @ccall library.symawe_n_solved(model::Ptr{Cvoid})::Cint
    solved = doubles(solved, (Int(n_solved),), "solved numbers")
    checked(@ccall library.symawe_use_aero(model::Ptr{Cvoid}, solved::Ptr{Cdouble})::Cint)
    return model
end

"""
    holds_anything(model)

Whether the model holds anything over a step, so that it matters where it is refreshed.
"""
holds_anything(model::Model) =
    (@ccall library.symawe_holds_anything(model::Ptr{Cvoid})::Cint) != 0

"""
    jacobian_prototype(model; solved=false)

A sparse matrix of the pattern that the Jacobian of [`rate!`](@ref) has at every state.
"""
function jacobian_prototype(model::Model; solved=false)
    pattern = Ref{SparseView}()
    checked(@ccall library.symawe_jacobian_pattern(model::Ptr{Cvoid}, solved::Cint,
                                                   pattern::Ref{SparseView})::Cint)
    GC.@preserve model begin
        starts = one_based(pattern[].column_start, model.n_states + 1)
        rows = one_based(pattern[].row, last(starts) - 1)
    end
    return SparseMatrixCSC(model.n_states, model.n_states, starts, rows,
                           zeros(length(rows)))
end

"""
    jacobian!(jacobian, model, x; solved=false)

Fill the `jacobian`, of the pattern of [`jacobian_prototype`](@ref), with that of
[`rate!`](@ref) at the state `x`.
"""
function jacobian!(jacobian::SparseMatrixCSC{Float64}, model::Model, x::Vector{Float64};
                   solved=false)
    length(x) == model.n_states || throw(DimensionMismatch("states"))
    values = nonzeros(jacobian)
    pattern = Ref{SparseView}()
    checked(@ccall library.symawe_jacobian_pattern(model::Ptr{Cvoid}, solved::Cint,
                                                   pattern::Ref{SparseView})::Cint)
    length(values) == unsafe_load(pattern[].column_start, model.n_states + 1) ||
        throw(DimensionMismatch("the matrix has another pattern than the Jacobian"))
    checked(@ccall library.symawe_jacobian(model::Ptr{Cvoid}, x::Ptr{Cdouble}, solved::Cint,
                                           values::Ptr{Cdouble})::Cint)
    return jacobian
end

"""
How [`find_equilibrium`](@ref) went: whether it `converged`, its Newton `iterations` and the
largest load left unbalanced, `residual` [N], [N m]; and what holds one kite there.

The pose is held against the `moment` [N m] about the base point, of which steering has to
supply the `steering_moment` about the tether. The kite's centre of mass has the `velocity`
[m/s], and the `sideslip` [rad] is from where a flying wing's nose points to its course,
else `NaN`.
"""
struct Equilibrium
    converged::Cint
    iterations::Cint
    residual::Cdouble
    moment::NTuple{3, Cdouble}
    velocity::NTuple{3, Cdouble}
    steering_moment::Cdouble
    sideslip::Cdouble
end

struct EquilibriumSettings
    hold_pose::Cint
    base_point::Cstring
    flying::Cint
    turn_rate::Cdouble
    branch::Cstring
    rtol::Cdouble
    max_iterations::Cint
end

"""
    find_equilibrium(model, x_guess, p; base_point=nothing, hold_pose=true, flying=false,
                     turn_rate=0, branch=nothing, rtol=1e-4, max_iterations=200)

The quasi-steady state near `x_guess` and an [`Equilibrium`](@ref) that says how it went, or
with several wings a vector of one for each wing's kite.

The pose of every kite, its elevation, azimuth and heading, is held about the `base_point`,
by default the one its wing flies about; without `hold_pose` everything is in balance. What
moves belongs to the kite of the wing nearest to it along segments, bodies and tubes. A kite
is at rest or, `flying`, moves as one piece at the velocity that keeps it from speeding up,
starting from that in `x_guess`, while it turns about its tether at `turn_rate` [rad/s], 0
on a great circle. The tethers keep their lengths, so a held pose needs the winches' brakes
on; damping against the ground and the wing's lag take no part.

Where the wing's circulation has several solutions, `branch` `"attached"` or `"stalled"`
starts the search from that of the wing as given at 5 or 20 degrees angle of attack, and
again where it has found balance; each other solve follows on from the last, without a
branch the first from what the model holds. It is converged where no load is left of more
than `rtol` times the kite's weight, the air's load and the external loads.
"""
function find_equilibrium(model::Model, x_guess, p; base_point=nothing, hold_pose=true,
                          flying=false, turn_rate=0, branch=nothing, rtol=1e-4,
                          max_iterations=200)
    x = zeros(model.n_states)
    found = Vector{Equilibrium}(undef, max(length(model.system.wings), 1))
    names = map(name -> isnothing(name) ? nothing : String(name), (base_point, branch))
    x_guess, p = given_state(model, x_guess), given_parameters(model, p)
    GC.@preserve names begin
        base, start = map(names) do name
            isnothing(name) ? Cstring(C_NULL) : Base.unsafe_convert(Cstring, name)
        end
        settings = Ref(EquilibriumSettings(hold_pose, base, flying, turn_rate, start, rtol,
                                           max_iterations))
        checked(@ccall library.symawe_find_equilibrium(
            model::Ptr{Cvoid}, x_guess::Ptr{Cdouble}, p::Ptr{Cdouble},
            settings::Ref{EquilibriumSettings}, x::Ptr{Cdouble},
            found::Ptr{Equilibrium})::Cint)
    end
    return x, length(found) == 1 ? only(found) : found
end

"""
    steer(model, x, p, moment; base_point=nothing, wing=1)

The parameters `p` with external loads added that turn the kite of the wing number `wing`
with the `moment` [N m] about the line from the `base_point`, by default the one the wing
flies about, to its centre of mass in the state `x`, shared by inertia.

The `steering_moment` of an [`Equilibrium`](@ref), applied anew at every step, flies the
kite along its path.
"""
function steer(model::Model, x, p, moment; base_point=nothing, wing=1)
    steered = copy(given_parameters(model, p))
    name = isnothing(base_point) ? C_NULL : String(base_point)
    checked(@ccall library.symawe_steer(
        model::Ptr{Cvoid}, given_state(model, x)::Ptr{Cdouble}, name::Cstring,
        (wing - 1)::Cint, moment::Cdouble, steered::Ptr{Cdouble})::Cint)
    return steered
end

"""
    find_steady_state(model, x, p; duration=2.0, dt=duration / 10)

The state after flying for `duration` [s] in steps of `dt` with every winch braked and a
rigid wing held on its sphere about the world's origin, the aerodynamics solved at every
step.
"""
function find_steady_state(model::Model, x, p; duration=2.0, dt=duration / 10)
    after = similar(given_state(model, x))
    checked(@ccall library.symawe_find_steady_state(
        model::Ptr{Cvoid}, given_state(model, x)::Ptr{Cdouble},
        given_parameters(model, p)::Ptr{Cdouble}, duration::Cdouble, dt::Cdouble,
        after::Ptr{Cdouble})::Cint)
    return after
end

"""
    reposition(model, x, transforms...; update_vel=false)

The state `x` turned to where the `transforms` of [`place!`](@ref) put it, each about its
base where it stands. The velocities turn along or, with `update_vel`, are those of turning
at the rates `elevation_vel`, `azimuth_vel` and `turn_rate` [deg/s] of the transforms. A
fixed point among the `points` of a transform moves where the model holds it, as
`reposition!` of SymbolicAWEModels.jl moves it.
"""
function reposition(model::Model, x, transforms...; update_vel=false)
    text, turned = transform_text(transforms), copy(given_state(model, x))
    checked(@ccall library.symawe_reposition(model::Ptr{Cvoid}, text::Cstring,
                                             update_vel::Cint, turned::Ptr{Cdouble})::Cint)
    return turned
end

"""
    simulate!(model, x, p, torque=nothing, dt=1 / model.run.sample_freq; torque_damp=0.9,
              reposition_every=0, transforms=(), go_on=false)

The states after each step of `dt` [s] from `x`, a column each. Every winch gets the torque
that holds it, of which the share `torque_damp` is that of the step before, and its number
of the step's column of `torque` [N m]. After every `reposition_every` steps, unless that is
0, the kite is put back where the `transforms` say, as by [`reposition`](@ref). Without a
`torque`, it is nothing for the `sim_time` of `model.run`. The run is checked first as by
[`check_run`](@ref), whose lines it warns of. With `go_on` it is the model's flight that is
gone on with, one that `simulate!` flew or [`load_flight!`](@ref) put there, as that call
would have with more steps: `x` is not read and the run not checked.
"""
function simulate!(model::Model, x, p, torque=nothing, dt=1 / model.run.sample_freq;
                   torque_damp=0.9, reposition_every=0, transforms=(), go_on=false)
    n_winches = layout(model, "p.torque")[2]
    torque = @something torque zeros(n_winches, round(Int, model.run.sim_time / dt))
    n_steps = size(torque, 2)
    torque = doubles(torque, (n_winches, n_steps), "torques")
    states = zeros(model.n_states, n_steps)
    return flown(model, states, @ccall library.symawe_simulate(
        model::Ptr{Cvoid}, given_state(model, x)::Ptr{Cdouble},
        given_parameters(model, p)::Ptr{Cdouble}, n_steps::Cint, dt::Cdouble,
        torque::Ptr{Cdouble}, torque_damp::Cdouble, reposition_every::Cint,
        transform_text(transforms)::Cstring, go_on::Cint, states::Ptr{Cdouble})::Cint)
end

"""
    FlightFailed

A step of a flight failed, for the reason `message` gives. `states` holds the states after
the steps before it, a column each; the model is where that step began.
"""
struct FlightFailed <: Exception
    message::String
    states::Matrix{Float64}
end
Base.showerror(io::IO, failure::FlightFailed) = print(
    io, "FlightFailed after ", size(failure.states, 2), " steps: ", failure.message)

"""The `states` that a flight stored, those of one that failed thrown with why it did."""
function flown(model, states, result)
    told = taken(@ccall library.symawe_warnings(model::Ptr{Cvoid})::Ptr{UInt8})
    foreach(warning -> (@warn warning), eachsplit(told, '\n'; keepempty=false))
    result == -1 || return states
    stored = @ccall library.symawe_n_stored(model::Ptr{Cvoid})::Cint
    throw(FlightFailed(last_error(), states[:, 1:stored]))
end

"""
    segment_stretch_stats(model, x, p)

The largest and the mean stretch of the segments in tension at a state, as shares of their
rest lengths, and the index of the most stretched one, 0 where none is in tension, as in
SymbolicAWEModels.jl. The two segments of a pulley count as one, the first.
"""
function segment_stretch_stats(model::Model, x, p)
    stretch, segment = zeros(2), Ref{Cint}(0)
    checked(@ccall library.symawe_segment_stretch_stats(
        model::Ptr{Cvoid}, given_state(model, x)::Ptr{Cdouble},
        given_parameters(model, p)::Ptr{Cdouble}, stretch::Ptr{Cdouble},
        segment::Ptr{Cint})::Cint)
    return stretch[1], stretch[2], Int(segment[]) + 1
end

"""
    check_run(model, x, p)

Refuse a state and parameters that would break a run, all that is wrong with them in one
message; return a line for each number that is only suspicious.
"""
function check_run(model::Model, x, p)
    told = taken(@ccall library.symawe_check_run(
        model::Ptr{Cvoid}, given_state(model, x)::Ptr{Cdouble},
        given_parameters(model, p)::Ptr{Cdouble})::Ptr{UInt8})
    return split(told, '\n'; keepempty=false)
end

struct LivePanel
    panel::Cint
    alpha::Cdouble
    reynolds::Cdouble
    confidence::Cdouble
    n_crit::Cdouble
    xtr_upper::Cdouble
    xtr_lower::Cdouble
    n_nodes::Cint
    n_samples::Cint
end

"""
    xfoil(section, angles)

XFoil's lift, drag and moment coefficient of a `section` of `check_live_polar`, a row for
each of the `angles` [rad] and NaN where it did not converge. It is there once Xfoil is
loaded.
"""
function xfoil end

"""
    check_live_polar(model; panel=nothing, reference=xfoil, ramp_step=deg2rad(1))

Another solver against the live polar that one panel flies by in the model's own state: the
`panel` given, or the one whose polar the network trusts least. Returns the `panel`, the
`alpha` [rad] compared at and the one `requested`, `reynolds`, the network's `confidence`,
and `cl`, `cd` and `cm`, each the live polar's and the reference's.

`reference(section, angles)` solves the panel's section as it is bent, with `x` and `y` in
chords from the trailing edge over the upper side and back, `reynolds`, `n_crit`,
`xtr_upper` and `xtr_lower`, and returns a row of lift, drag and moment coefficient for each
of the `angles` [rad], NaN where it found none: XFoil after `using Xfoil`. The angles go
from zero to the panel's in steps of `ramp_step`, as a viscous solver is marched, and the
polars are compared at the nearest it solved.
"""
function check_live_polar(model::Model; panel=nothing, reference=xfoil,
                          ramp_step=deg2rad(1.0))
    reference === xfoil && isempty(methods(xfoil)) &&
        error("check_live_polar compares with XFoil after `using Xfoil`, or with a " *
              "`reference` that is given")
    found = Ref{LivePanel}()
    checked(@ccall library.symawe_check_live_polar(
        model::Ptr{Cvoid}, (isnothing(panel) ? -1 : panel - 1)::Cint,
        found::Ptr{LivePanel})::Cint)
    live = found[]
    x, y = zeros(live.n_nodes), zeros(live.n_nodes)
    checked(@ccall library.symawe_live_contour(model::Ptr{Cvoid}, x::Ptr{Cdouble},
                                               y::Ptr{Cdouble})::Cint)
    section = (; x, y, live.reynolds, live.n_crit, live.xtr_upper, live.xtr_lower)
    ramp = sign(live.alpha) .* (0:abs(ramp_step):abs(live.alpha))
    angles = unique!([ramp; live.alpha])
    solved = reference(section, angles)
    usable = findall(!isnan, solved[:, 1])
    at = isempty(usable) ? length(angles) :
        usable[argmin(abs.(angles[usable] .- live.alpha))]
    flown = zeros(3)
    checked(@ccall library.symawe_live_coefficients(
        model::Ptr{Cvoid}, angles[at:at]::Ptr{Cdouble}, 1::Cint, flown::Ptr{Cdouble})::Cint)
    cl, cd, cm = tuple.(flown, solved[at, :])
    return (; panel=live.panel + 1, alpha=angles[at], requested=live.alpha, live.reynolds,
            live.confidence, cl, cd, cm)
end

"""
    save_state(path, model, x, p)

Write a state and parameters as a JSON file that names whose each number is.
"""
function save_state(path, model::Model, x, p)
    write(path, taken(@ccall library.symawe_write_state(
        model::Ptr{Cvoid}, given_state(model, x)::Ptr{Cdouble},
        given_parameters(model, p)::Ptr{Cdouble})::Ptr{UInt8}))
    return path
end

"""
    load_state(path, model)

The state and the parameters of a file of [`save_state`](@ref), refused unless it is of the
same fields and components.
"""
function load_state(path, model::Model)
    text, x, p = read(path, String), zeros(model.n_states), zeros(model.n_parameters)
    checked(@ccall library.symawe_read_state(model::Ptr{Cvoid}, text::Cstring,
                                             x::Ptr{Cdouble}, p::Ptr{Cdouble})::Cint)
    return x, p
end

"""
    start!(model, x=nothing; abstol=model.run.abs_tol, reltol=model.run.rel_tol, warm=false)

Begin a flight at the state `x`, by default the one the model is at; the tolerances
bound the error of a step as the `solver` of `model.run` takes them. A `warm` one takes the
wing's circulation from where the model was last evaluated, as at the state that
[`find_equilibrium`](@ref) found; others solve it from none.
"""
function start!(model::Model, x=nothing; abstol=model.run.abs_tol,
                reltol=model.run.rel_tol, warm=false)
    x = given_state(model, x)
    checked(@ccall library.symawe_start(model::Ptr{Cvoid}, x::Ptr{Cdouble}, abstol::Cdouble,
                                        reltol::Cdouble, warm::Cint)::Cint)
    return model
end

"""
    step!(model, duration=1 / model.run.sample_freq)
    step!(model, p, duration=1 / model.run.sample_freq)

The state after `duration` [s] more, the parameters `p` held, by default the model's own.
"""
step!(model::Model, duration::Real=1 / model.run.sample_freq) =
    vec(fly!(model, 1, duration))
step!(model::Model, p::AbstractVector, duration=1 / model.run.sample_freq) =
    vec(fly!(model, reshape(given_parameters(model, p), :, 1), duration))

"""
    fly!(model, n_steps, duration=1 / model.run.sample_freq)
    fly!(model, parameters, duration=1 / model.run.sample_freq)

The state after each further step of `duration` [s], a column each: `n_steps` with the
model's own parameters, or step k with column k of `parameters` held.
"""
fly!(model::Model, n_steps::Integer, duration=1 / model.run.sample_freq) =
    fly_with!(model, C_NULL, n_steps, duration)
function fly!(model::Model, parameters::AbstractMatrix,
              duration=1 / model.run.sample_freq)
    n_steps = size(parameters, 2)
    p = doubles(parameters, (model.n_parameters, n_steps), "parameters")
    return fly_with!(model, p, n_steps, duration)
end

function fly_with!(model, p, n_steps, duration)
    states = zeros(model.n_states, n_steps)
    return flown(model, states, @ccall library.symawe_fly(
        model::Ptr{Cvoid}, n_steps::Cint, duration::Cdouble, p::Ptr{Cdouble},
        states::Ptr{Cdouble})::Cint)
end

"""
    save_flight(path, model)

Write where the flight is as a JSON file: a file of [`save_state`](@ref) that also holds the
constants, the time, the wing's circulation and whatever else going on depends on.
"""
function save_flight(path, model::Model)
    write(path, taken(@ccall library.symawe_write_flight(model::Ptr{Cvoid})::Ptr{UInt8}))
    return path
end

"""
    load_flight!(path, model)

Put the model where a file of [`save_flight`](@ref) says, refused unless it is of the same
fields and components. It flies on as the model that wrote it would have, to the last bit;
its log stays as it is.
"""
function load_flight!(path, model::Model)
    text = read(path, String)
    checked(@ccall library.symawe_read_flight(model::Ptr{Cvoid}, text::Cstring)::Cint)
    return model
end

"""
    Log

The time [s] of a flight and some of its fields after each of its steps: the one a model
keeps, `model.log`, which grows as it flies, or one of a file. `log.time` is the time after
each step, `log.fields` the names of its fields, `log[field]` a field after every step,
(numbers, components, steps), and `log.states` the states, a column each.
"""
mutable struct Log <: Handle
    handle::Ptr{Cvoid}
    model::Union{Model,Nothing} # whose log it is, which lasts as long as the model
    Log(model::Model) =
        new((@ccall library.symawe_log_of(model::Ptr{Cvoid})::Ptr{Cvoid}), model)
    Log(handle::Ptr{Cvoid}) = finalizer(new(checked(handle), nothing)) do log
        @ccall library.symawe_free_log(log::Ptr{Cvoid})::Cvoid
    end
end

Base.length(log::Log) = Int(@ccall library.symawe_log_n_steps(log::Ptr{Cvoid})::Cint)
Base.propertynames(::Log) = (:time, :fields, :states)

function Base.getproperty(log::Log, name::Symbol)
    name === :time && return log_time(log)
    name === :fields && return log_fields(log)
    name === :states &&
        return reduce(vcat, (reshape(log[field], :, length(log)) for field in log.fields
                             if startswith(field, "x.")))
    return getfield(log, name)
end

function log_time(log)
    time = zeros(length(log))
    checked(@ccall library.symawe_log_time(log::Ptr{Cvoid}, time::Ptr{Cdouble})::Cint)
    return time
end

function log_fields(log)
    count = @ccall library.symawe_log_n_fields(log::Ptr{Cvoid})::Cint
    name(k) = @ccall library.symawe_log_field_name(log::Ptr{Cvoid}, k::Cint)::Cstring
    return [unsafe_string(name(k)) for k in 0:count-1]
end

function Base.getindex(log::Log, field::AbstractString)
    size, count = Ref{Cint}(), Ref{Cint}()
    checked(@ccall library.symawe_log_field_shape(log::Ptr{Cvoid}, field::Cstring,
                                                  size::Ref{Cint}, count::Ref{Cint})::Cint)
    numbers = zeros(size[], count[], length(log))
    checked(@ccall library.symawe_log_read(log::Ptr{Cvoid}, field::Cstring,
                                           numbers::Ptr{Cdouble})::Cint)
    return numbers
end

"""
    column_names(log, field)

The names of the components that the columns of a `field` of a [`Log`](@ref) belong to,
none where they have no names.
"""
function column_names(log::Log, field)
    name(k) = @ccall library.symawe_log_column_name(log::Ptr{Cvoid}, field::Cstring,
                                                    k::Cint)::Cstring
    names = [name(k) for k in 0:size(log[field], 2)-1]
    return any(==(C_NULL), names) ? String[] : unsafe_string.(names)
end

"""
    keep_log!(model, fields...)

Keep a [`Log`](@ref) of the flight from here on, empty at first and whenever a flight
starts: the time, the state and the `fields` after every step, each as it is at the new
state with what the step held; without `fields`, every property that a model works out. It
stays when a step fails.
"""
function keep_log!(model::Model, fields::AbstractString...)
    names = isempty(fields) ? C_NULL : collect(String, fields)
    checked(@ccall library.symawe_keep_log(model::Ptr{Cvoid}, names::Ptr{Cstring},
                                           length(fields)::Cint)::Cint)
    return model.log
end

"""
    save_log(path, log)

Write a [`Log`](@ref) as a JSON file that holds every number as it is.
"""
function save_log(path, log::Log)
    write(path, taken(@ccall library.symawe_write_log(log::Ptr{Cvoid})::Ptr{UInt8}))
    return path
end

"""
    load_log(path)

The [`Log`](@ref) of a file that [`save_log`](@ref) wrote.
"""
load_log(path) =
    Log(@ccall library.symawe_read_log(read(path, String)::Cstring)::Ptr{Cvoid})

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

end
