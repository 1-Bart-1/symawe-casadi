# SPDX-License-Identifier: MPL-2.0
# Reads out of a run of SymbolicAWEModels.jl what this library's model of the same system
# needs to be put in the same state, and what it is then compared by, under this library's
# names.

using JSON, KiteGeometry, KiteUtils, LinearAlgebra, ModelingToolkit, SymbolicAWEModels
using VortexStepMethod
using SymbolicAWEModels: init!, next_step!, wing_body
using ModelingToolkit: getu, unknowns

const SAM = SymbolicAWEModels
const WAKE_LAG = Symbol("aero_1₊wagner_state")

"The `quantity` of every item of `collection`, as plain vectors or numbers."
values_of(sam, collection, quantity) =
    [collect(run_value(sam, collection, i, quantity))
     for i in eachindex(getproperty(sam.definition, collection))]

"The names of the items of `collection`."
names_of(sam, collection) =
    [string(item.name) for item in getproperty(sam.definition, collection)]

"""What the compiled system of `sam` gives for its array `name`, at the state of its
integrator."""
observed(sam, name) =
    getu(sam.prob.sys, collect(getproperty(sam.prob.sys, name)))(sam.integrator)

"""The rates of the unknowns whose name starts with `prefix`, by index, as the right-hand
side of `sam` gives them."""
function rates_of(sam, prefix)
    integrator, found = sam.integrator, Dict{Int, Float64}()
    du = similar(integrator.u)
    integrator.f(du, integrator.u, integrator.p, integrator.t)
    for (k, unknown) in enumerate(string.(unknowns(sam.prob.sys)))
        name = replace(unknown, "(t)" => "", "(" => "", ")" => "")
        parts = match(r"^(.*)\[(\d+)\]$", name)
        parts !== nothing && parts[1] == prefix && (found[parse(Int, parts[2])] = du[k])
    end
    return [get(found, i, 0.0) for i in 1:maximum(keys(found); init=0)]
end

"Whether the first wing of `sam` lags by Wagner's function."
lags(sam) = !isempty(sam.aero) && SAM.wagner_enabled(sam.aero[1])

"The state of `sam` now."
function state(sam)
    now = Dict{String, Any}(
        "pos" => values_of(sam, :points, :pos_w), "vel" => values_of(sam, :points, :vel_w),
        "pulley_len" => values_of(sam, :pulleys, :len),
        "pulley_vel" => values_of(sam, :pulleys, :vel),
        "tether_len" => values_of(sam, :tethers, :len),
        "winch_vel" => values_of(sam, :winches, :vel),
        "body_pos" => values_of(sam, :bodies, :pos_w),
        "body_vel" => values_of(sam, :bodies, :vel_w),
        "body_quat" => values_of(sam, :bodies, :Q_b_to_w),
        "body_omega" => values_of(sam, :bodies, :ω_b),
        "station_twist" => values_of(sam, :spanwise_stations, :twist),
        "station_twist_vel" => values_of(sam, :spanwise_stations, :twist_ω))
    lags(sam) && (now["wake_lag"] = observed_lag(sam))
    return now
end

observed_lag(sam) =
    getu(sam.prob.sys, collect(sam.prob.sys.aero_1.wagner_state))(sam.integrator)

"The wake `sam` flies its next step on, where its first wing holds one."
function wake(sam)
    holds = !isempty(sam.aero) && hasproperty(sam.aero[1], :v_ind) &&
        hasproperty(sam.aero[1], :chord_weight)
    holds || return Dict{String, Any}()
    return Dict{String, Any}("induced_vel" => collect.(eachcol(sam.aero[1].v_ind)),
                             "chord_weight" => copy(sam.aero[1].chord_weight))
end

"""What `sam` makes of its state now, on the wake it flies its next step on: the rates of
it, forces, and that wake."""
function response(sam)
    SAM.update_run_state!(sam.prob, sam.integrator, sam)
    rows(matrix) = collect.(eachcol(matrix))
    found = merge(wake(sam), Dict{String, Any}("rates" => Dict{String, Any}(),
                                               "outputs" => Dict{String, Any}()))
    rates, outputs = found["rates"], found["outputs"]
    if !isempty(sam.definition.points)
        rates["vel"] = rows(observed(sam, :acc))
        outputs["force"] = values_of(sam, :points, :force)
    end
    if !isempty(sam.definition.bodies)
        rates["body_vel"] = rows(observed(sam, :body_acc_w))
        rates["body_omega"] = rows(observed(sam, :body_α_b))
    end
    isempty(sam.definition.pulleys) || (rates["pulley_vel"] = rates_of(sam, "pulley_vel"))
    isempty(sam.definition.winches) || (rates["winch_vel"] = observed(sam, :winch_acc))
    isempty(sam.definition.segments) ||
        (outputs["tension"] = values_of(sam, :segments, :force))
    isempty(sam.definition.tethers) || (outputs["winch_force"] =
        [norm(run_value(sam, :winches, i, :force))
         for i in eachindex(sam.definition.winches)])
    if !isempty(sam.definition.wings)
        for quantity in (:aero_force_b, :aero_moment_b, :heading, :course, :elevation,
                         :azimuth)
            outputs[string(quantity)] = values_of(sam, :wings, quantity)
        end
        rates["station_twist_vel"] = rates_of(sam, "twist_ω")
        air = values_of(sam, :points, :apparent_mass)
        any(!iszero, air) && (found["carried_air"] = air)
        lags(sam) && (rates["wake_lag"] = rates_of(sam, string(WAKE_LAG)))
    end
    return merge(found, linearization(sam))
end

"""What the first wing of `sam` is linearized about and to, where it is: its inputs, its
coefficients there, and their derivatives to each input in turn."""
function linearization(sam)
    (isempty(sam.aero) || !(sam.aero[1] isa AeroLinearized)) && return Dict{String, Any}()
    mode = sam.aero[1]
    return Dict{String, Any}("aero_inputs" => copy(mode.aero_y),
        "aero_coefficients" => copy(mode.aero_x),
        "aero_jacobian" => collect.(eachcol(mode.aero_jac)))
end

"Bring `sam` to rest in the shape it has, and solve its aerodynamics there."
function halt!(sam)
    still!(collection, quantity) =
        for i in eachindex(getproperty(sam.definition, collection))
            still = zero(run_value(sam, collection, i, quantity))
            set_run_value!(sam, collection, i, quantity, still)
        end
    foreach(splat(still!), ((:points, :vel_w), (:pulleys, :vel), (:winches, :vel)))
    SAM.fit_body_frames!(sam)
    foreach(splat(still!), ((:bodies, :vel_w), (:bodies, :ω_b),
                            (:spanwise_stations, :twist_ω)))
    SAM.reinit!(sam, sam.prob, sam.integrator.alg; prn=false)
    return solve!(sam)
end

"Solve what `sam` holds of its aerodynamics again at the state it is at."
function solve!(sam)
    SAM.update_run_state!(sam.prob, sam.integrator, sam)
    SAM.refresh_aero!(sam)
    SAM.sync_aero_params!(sam.prob.param_sync, sam.integrator, sam)
    return sam
end

"""Step `sam` `n_steps` times by `dt` [s] under the winch set values `control`; return the
state at the start and after every step, with the response at both ends, with `solved` on
aerodynamics solved there."""
function recorded_flight(sam, n_steps, dt, control=nothing; solved=false)
    at_end() = merge(state(sam), response(solved ? solve!(sam) : sam))
    log = [at_end()]
    for step in 1:n_steps
        next_step!(sam; set_values=control, dt, vsm_interval=1)
        push!(log, step == n_steps ? at_end() : state(sam))
    end
    return log
end

"The settings this library reads, of the run `sam`."
function settings(sam)
    set = sam.set
    return Dict(
        "system" => Dict("g_earth" => set.g_earth),
        "tether" => Dict("cd_tether" => set.cd_tether, "rel_damping" => set.rel_damping),
        "environment" => Dict("wind_vec" => collect(set.wind_vec),
            "profile_law" => Int(set.profile_law), "h_ref" => set.h_ref,
            "alpha" => set.alpha, "z0" => set.z0, "rho_0" => set.rho_0,
            "temp_ref" => set.temp_ref, "height_gnd" => set.height_gnd),
        "kite" => Dict("mass" => set.mass, "alpha_cl" => set.alpha_cl,
                       "cl_list" => set.cl_list, "alpha_cd" => set.alpha_cd,
                       "cd_list" => set.cd_list),
        "winch" => Dict("drum_radius" => set.drum_radius, "gear_ratio" => set.gear_ratio,
            "inertia_total" => set.inertia_total, "f_coulomb" => set.f_coulomb,
            "c_vf" => set.c_vf))
end

"Write `recording` as gzipped JSON to `path`."
function write_recording(path, recording)
    mkpath(dirname(path))
    open(io -> JSON.print(io, recording), `gzip -9n`, "w", open(path, "w"))
end
