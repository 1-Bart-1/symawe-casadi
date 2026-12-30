"Path of the NeuralFoil weights of the package."
const NEURALFOIL_WEIGHTS_DIR =
    normpath(joinpath(@__DIR__, "..", "..", "data", "neuralfoil"))

"""
    NeuralFoilModel

A NeuralFoil network: the directory of its weights and its size, one of "xxsmall",
"xsmall", "small", "medium", "large", "xlarge", "xxlarge" and "xxxlarge". The compiled
solver keeps the weights, see [`load_neuralfoil_model`](@ref).
"""
struct NeuralFoilModel
    weights_dir::String
    model_size::String
end

"The networks the library has read in this session, only used while holding the lock."
const NETWORKS = Dict{NeuralFoilModel, Ptr{Cvoid}}()
const NETWORKS_LOCK = ReentrantLock()

__init__() = empty!(NETWORKS)

"""
    load_neuralfoil_model(model_size::String="xlarge"; weights_dir=nothing)
        -> NeuralFoilModel

Read the weights of a NeuralFoil network from the `.npz` files in `weights_dir`, by default
those of the package. Each network is read once per session.
"""
function load_neuralfoil_model(model_size::String="xlarge"; weights_dir=nothing)
    directory = isnothing(weights_dir) ? NEURALFOIL_WEIGHTS_DIR : String(weights_dir)
    model = NeuralFoilModel(directory, model_size)
    network(model)
    return model
end

"""
    network(model::NeuralFoilModel) -> Ptr{Cvoid}

The library's handle of `model`, whose weights it reads where it has not yet.
"""
function network(model::NeuralFoilModel)
    lock(NETWORKS_LOCK)
    try
        handle = get(NETWORKS, model, C_NULL)
        return handle == C_NULL ? (NETWORKS[model] = read_network(model)) : handle
    finally
        unlock(NETWORKS_LOCK)
    end
end

"""
    read_network(model::NeuralFoilModel) -> Ptr{Cvoid}

A new handle of the library for the weights `model` names.
"""
function read_network(model::NeuralFoilModel)
    for file in ("nn-$(model.model_size).npz", "scaled_input_distribution.npz")
        isfile(joinpath(model.weights_dir, file)) ||
            error("NeuralFoil weights not found: $(joinpath(model.weights_dir, file))")
    end
    handle = Ref{Ptr{Cvoid}}(C_NULL)
    checked(@ccall library.vsm_load_neuralfoil(model.weights_dir::Cstring,
        model.model_size::Cstring, handle::Ptr{Ptr{Cvoid}})::Cint)
    return handle[]
end

"""
    neuralfoil_stations(model::NeuralFoilModel) -> Vector{Float64}

The chord fractions the network gives the edge velocities at.
"""
function neuralfoil_stations(model::NeuralFoilModel)
    n_stations = Ref{Cint}(0)
    checked(@ccall library.vsm_neuralfoil_station_count(network(model)::Ptr{Cvoid},
        n_stations::Ptr{Cint})::Cint)
    stations = zeros(n_stations[])
    checked(@ccall library.vsm_neuralfoil_stations(network(model)::Ptr{Cvoid},
        stations::Ptr{Cdouble})::Cint)
    return stations
end

"""
    AirfoilCases(n_cases)

What NeuralFoil is asked: a column of `airfoils` ([`write_airfoil!`](@ref)) per case, at the
angle of attack `alpha` [rad] and Reynolds number, with the critical amplification factor
and the chord fractions each surface is tripped at. Starts with free transition.
"""
struct AirfoilCases
    airfoils::Matrix{Float64}
    alpha::Vector{Float64}
    reynolds::Vector{Float64}
    n_crit::Vector{Float64}
    xtr_upper::Vector{Float64}
    xtr_lower::Vector{Float64}
end

AirfoilCases(n_cases::Int) = AirfoilCases(zeros(2NEURALFOIL_WEIGHTS + 2, n_cases),
    zeros(n_cases), zeros(n_cases), fill(9.0, n_cases), ones(n_cases), ones(n_cases))

"""
    AirfoilResponse(n_cases, n_stations=0)

What NeuralFoil answers of `n_cases`: the coefficients with their confidence and, where
`n_stations` are wanted, the edge velocities over the free stream (stations × cases).
"""
struct AirfoilResponse
    cl::Vector{Float64}
    cd::Vector{Float64}
    cm::Vector{Float64}
    confidence::Vector{Float64}
    ue_upper::Matrix{Float64}
    ue_lower::Matrix{Float64}
end

AirfoilResponse(n_cases::Int, n_stations::Int=0) =
    AirfoilResponse((zeros(n_cases) for _ in 1:4)...,
                    (zeros(n_stations, n_cases) for _ in 1:2)...)

"The place of `array` for the library, which leaves out what is empty."
pointer_or_null(array) = isempty(array) ? Ptr{Cdouble}(C_NULL) : pointer(array)

"""
    evaluate!(response::AirfoilResponse, model::NeuralFoilModel, cases::AirfoilCases)
        -> response

Evaluate all `cases` in one pass of the network, with its symmetry about the chord line
enforced by averaging each case with its mirror image. Allocates nothing.
"""
function evaluate!(response::AirfoilResponse, model::NeuralFoilModel, cases::AirfoilCases)
    n_cases = same_length(cases.alpha, response.cl)
    GC.@preserve response cases begin
        flow = Ref(AirfoilFlowPointers(pointer(cases.alpha), pointer(cases.reynolds),
            pointer(cases.n_crit), pointer(cases.xtr_upper), pointer(cases.xtr_lower)))
        out = Ref(AirfoilResponsePointers(pointer(response.cl), pointer(response.cd),
            pointer(response.cm), pointer(response.confidence),
            C_NULL, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL,
            pointer_or_null(response.ue_upper), pointer_or_null(response.ue_lower)))
        checked_input(@ccall library.vsm_evaluate_neuralfoil(network(model)::Ptr{Cvoid},
            n_cases::Cint, cases.airfoils::Ptr{Cdouble}, flow::Ptr{AirfoilFlowPointers},
            out::Ptr{AirfoilResponsePointers})::Cint)
    end
    return response
end

"""
    NeuralFoilResult

Results from NeuralFoil aerodynamic analysis.
"""
struct NeuralFoilResult
    alpha::Vector{Float64}
    CL::Vector{Float64}
    CD::Vector{Float64}
    CM::Vector{Float64}
    analysis_confidence::Vector{Float64}
end

"""
    neuralfoil_aero(params::KulfanParameters, alpha, Re;
                    model_size="xlarge", weights_dir=nothing, kwargs...)
    neuralfoil_aero(x::Vector, y::Vector, alpha, Re; kwargs...)

Compute aerodynamic coefficients using NeuralFoil, for coordinates `(x, y)` after fitting
Kulfan parameters to them.

# Arguments
- `params`: Kulfan CST parameters
- `alpha`: Angle of attack in degrees (scalar or vector)
- `Re`: Reynolds number (scalar or one per angle)
- `model_size`: Neural network size (default "xlarge")
- `weights_dir`: Directory containing weight files

# Keyword Arguments
Each a number or one per angle:
- `n_crit`: Critical amplification factor (default 9.0)
- `xtr_upper`: Upper surface transition location (default 1.0)
- `xtr_lower`: Lower surface transition location (default 1.0)

# Returns
- `NeuralFoilResult`: CL, CD, CM and analysis confidence
"""
function neuralfoil_aero(params::KulfanParameters, alpha, Re;
                         model_size::String="xlarge", weights_dir=nothing, flow...)
    model = load_neuralfoil_model(model_size; weights_dir)
    angles = Float64[alpha;]
    (; cl, cd, cm, confidence) = evaluate!(AirfoilResponse(length(angles)), model,
                                           angle_cases(params, angles, Re; flow...))
    return NeuralFoilResult(angles, cl, cd, cm, confidence)
end

neuralfoil_aero(x::Vector, y::Vector, alpha, Re; kwargs...) =
    neuralfoil_aero(fit_kulfan_parameters(x, y), alpha, Re; kwargs...)

"""
    angle_cases(params, angles, Re; n_crit=9.0, xtr_upper=1.0, xtr_lower=1.0)
        -> AirfoilCases

One airfoil at every one of `angles` [deg]; the other arguments are numbers or vectors with
an entry per angle.
"""
function angle_cases(params::KulfanParameters, angles, Re; n_crit=9.0, xtr_upper=1.0,
                     xtr_lower=1.0)
    cases = AirfoilCases(length(angles))
    for case in eachindex(angles)
        write_airfoil!(cases.airfoils, case, params)
    end
    cases.alpha .= deg2rad.(angles)
    cases.reynolds .= Re
    cases.n_crit .= n_crit
    cases.xtr_upper .= xtr_upper
    cases.xtr_lower .= xtr_lower
    return cases
end

"""
    neuralfoil_section(params, alpha, Re; kwargs...) -> NamedTuple

Full NeuralFoil evaluation returning integrated coefficients and the surface
pressure distribution reconstructed from the predicted edge-velocity ratios
(`Cp = 1 - (ue/vinf)^2`) at NeuralFoil's `N` fixed station x/c.

Returns `(; alpha, cl, cd, cm, confidence, x, cp_upper, cp_lower, ue_upper,
ue_lower)`, with `x` of length `N` and the four matrices sized `N × n_alpha`. A
reconstruction should interpolate `ue` and square afterwards: it is linear in arc
length through a stagnation point, where `Cp` is quadratic.
"""
function neuralfoil_section(params::KulfanParameters, alpha, Re;
                            model_size::String="large", weights_dir=nothing, flow...)
    model = load_neuralfoil_model(model_size; weights_dir)
    angles, x = Float64[alpha;], neuralfoil_stations(model)
    (; cl, cd, cm, confidence, ue_upper, ue_lower) =
        evaluate!(AirfoilResponse(length(angles), length(x)), model,
                  angle_cases(params, angles, Re; flow...))
    return (; alpha=angles, cl, cd, cm, confidence, x, cp_upper=1 .- ue_upper .^ 2,
            cp_lower=1 .- ue_lower .^ 2, ue_upper, ue_lower)
end
