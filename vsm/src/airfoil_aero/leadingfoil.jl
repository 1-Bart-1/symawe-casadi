"""
    InflatableProfile(; t, eta, kappa, delta, lambda, phi=0.65)

Shape of an airfoil with an inflated leading edge, by the parameters of K. R. G. Masure's
thesis (TU Delft, 2025), over chord but for `delta`. It is `struct vsm_inflatable_profile`.
"""
@with_kw struct InflatableProfile
    "diameter of the tube"
    t::Cdouble
    "chordwise position of the largest camber"
    eta::Cdouble
    "largest camber"
    kappa::Cdouble
    "reflex of the trailing edge [deg]"
    delta::Cdouble
    "tension of the camber"
    lambda::Cdouble
    "tension of the leading edge; away from 0.65 only the confidence falls"
    phi::Cdouble = 0.65
end

"""
    leadingfoil_aero(profile::InflatableProfile, alpha, Re) -> NeuralFoilResult

Coefficients and confidence of `profile` at ascending angles `alpha` [deg], over the whole
circle, from the network of LeadingFoil.jl, which is trained on Masure's computed flows. The confidence
falls from 1 to 0 away from the shapes, angles and Reynolds numbers of the training.
"""
function leadingfoil_aero(profile::InflatableProfile, alpha, Re)
    angles = Float64[alpha;]
    cl, cd, cm, confidence = (zeros(length(angles)) for _ in 1:4)
    surface = (Float64[] for _ in 1:4)
    sweep_leadingfoil!((cl, cd, cm, confidence, surface...), profile, deg2rad.(angles), Re)
    return NeuralFoilResult(angles, cl, cd, cm, confidence)
end

"Nodes of the contour that the library gives an [`InflatableProfile`](@ref)."
const INFLATABLE_NODES = 160

"""
    leadingfoil_section_aero(profile::InflatableProfile, alpha, Re) -> SectionAero

Pressure and friction on the surface of `profile` at ascending angles `alpha` [rad], in the
form that a wing's sections take. The pressure is LeadingFoil's, beyond -10° and 22° that at
these; the friction is that of a flat plate.
"""
function leadingfoil_section_aero(profile::InflatableProfile, alpha, Re)
    angles = Float64[alpha;]
    x, y = (zeros(INFLATABLE_NODES, 1) for _ in 1:2)
    cp, cf = (zeros(INFLATABLE_NODES, length(angles), 1) for _ in 1:2)
    coefficients = (Float64[] for _ in 1:4)
    sweep_leadingfoil!((coefficients..., x, y, cp, cf), profile, angles, Re)
    return SectionAero(angles, [0.0], x, y, cp, cf)
end

"""
    sweep_leadingfoil!(out, profile::InflatableProfile, alpha, Re) -> out

Fill the arrays `cl`, `cd`, `cm`, `confidence`, `x`, `y`, `cp` and `cf` of `out`, `struct
vsm_sweep` of the library, at the angles `alpha` [rad]; those that are empty are left out.
"""
function sweep_leadingfoil!(out::NTuple{8, Array{Float64}}, profile, alpha, Re)
    GC.@preserve out checked_input(@ccall library.vsm_sweep_leadingfoil(
        Ref(profile)::Ptr{InflatableProfile}, Re::Cdouble, length(alpha)::Cint,
        alpha::Ptr{Cdouble},
        Ref(pointer_or_null.(out))::Ptr{NTuple{8, Ptr{Cdouble}}})::Cint)
    return out
end

"Whether LeadingFoil was trained on airfoils like `profile` at the Reynolds number `Re`."
function leadingfoil_knows(profile::InflatableProfile, Re)
    known = Ref{Cint}()
    checked_input(@ccall library.vsm_leadingfoil_knows(
        Ref(profile)::Ptr{InflatableProfile}, Re::Cdouble, known::Ptr{Cint})::Cint)
    return known[] != 0
end
