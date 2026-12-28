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

Coefficients and confidence of `profile` at the angles `alpha` [deg], over the whole circle,
from the network of LeadingFoil.jl, which is trained on Masure's computed flows. The
confidence falls from 1 to 0 away from the shapes, angles and Reynolds numbers of the
training.
"""
function leadingfoil_aero(profile::InflatableProfile, alpha, Re)
    angles = Float64[alpha;]
    cl, cd, cm, confidence = (zeros(length(angles)) for _ in 1:4)
    checked_input(@ccall library.vsm_evaluate_leadingfoil(
        Ref(profile)::Ptr{InflatableProfile}, Re::Cdouble, length(angles)::Cint,
        deg2rad.(angles)::Ptr{Cdouble}, cl::Ptr{Cdouble}, cd::Ptr{Cdouble},
        cm::Ptr{Cdouble}, confidence::Ptr{Cdouble})::Cint)
    return NeuralFoilResult(angles, cl, cd, cm, confidence)
end

"Whether LeadingFoil was trained on airfoils like `profile` at the Reynolds number `Re`."
function leadingfoil_knows(profile::InflatableProfile, Re)
    known = Ref{Cint}()
    checked_input(@ccall library.vsm_leadingfoil_knows(
        Ref(profile)::Ptr{InflatableProfile}, Re::Cdouble, known::Ptr{Cint})::Cint)
    return known[] != 0
end
