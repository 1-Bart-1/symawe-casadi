"""
    KulfanBasis(; n_stations=60, n_weights=8, ridge=1e-3)

The fixed CST basis a shape deformation is projected onto: chord stations `x` in
`[0, 1]` and the ridge-regularised inverse `projection` of the class-times-Bernstein
matrix `C(x)·B(x)` those stations span.

`ridge` is the Tikhonov weight, relative to the basis' own largest singular value, that
keeps the projection from answering a deflection it cannot represent with weights far
larger than the airfoil they correct. A plain pseudoinverse has no such bound: a kinked
deflection — a strut buckling is one — lands on the basis' weakest directions and comes
back amplified a hundredfold and alternating in sign, which is not an airfoil. The ridge
trades a small, measured under-response on deflections the basis *can* hold for a bounded
answer on the ones it cannot.

CST is linear in its weights, so a surface displacement is a matvec against this
constant matrix — never a refit. Refitting inside a loop is not an option: the Kulfan
fit is non-unique, so the same shape fitted twice returns weight vectors differing by
more than the deformation signal, which reaches the polars as frame-to-frame jitter.

`C(1) = 0`, so the parameterisation cannot put the trailing edge off the chord line.
Deflections must therefore be measured **against the deformed chord**, with the chord
rotation and stretch taken from the leading- and trailing-edge points; what is left is
the representable residual.
"""
struct KulfanBasis
    "Chord stations the deflection is sampled on, ascending in `[0, 1]`."
    x::Vector{Float64}
    "`n_weights × length(x)` regularised inverse of `C(x)·B(x)`, deflection to weights."
    projection::Matrix{Float64}
    "Number of CST weights per surface, matching the airfoil being deformed."
    n_weights::Int
    "Tikhonov weight of the projection, relative to the basis' largest singular value."
    ridge::Float64
end

function KulfanBasis(; n_stations::Int=60, n_weights::Int=NEURALFOIL_WEIGHTS,
                     ridge::Real=1e-3)
    x, projection = zeros(n_stations), zeros(n_weights, n_stations)
    checked_input(@ccall library.vsm_deflection_basis(n_stations::Cint, n_weights::Cint,
        ridge::Cdouble, x::Ptr{Cdouble}, projection::Ptr{Cdouble})::Cint)
    return KulfanBasis(x, projection, n_weights, Float64(ridge))
end

"""
    deform_kulfan(basis, base, upper_deflection, lower_deflection) -> KulfanParameters
    deform_kulfan(basis, base, camber) -> KulfanParameters

Add a surface deflection to a fixed set of Kulfan parameters, both deflections sampled
on `basis.x` and normalized by chord. The three-argument form applies one camber
deflection to both surfaces, leaving the thickness distribution untouched; the
four-argument form deforms the surfaces independently, which is what a double-skin
membrane with its own upper and lower control points needs.

Each deflection is first reduced to the part the basis can carry, see
[`chord_residual`](@ref): the straight line through its own endpoints is a chord
rotation and translation, which the basis cannot express and `pinv` answers with
runaway weights. Take that line from [`chord_line`](@ref) if the frame the deflection
was measured in has not already absorbed it.

The leading-edge weight and the trailing-edge thickness are carried over unchanged:
they are the two shape freedoms a chord-referenced deflection cannot resolve.
"""
function deform_kulfan(basis::KulfanBasis, base::KulfanParameters,
                       upper_deflection::AbstractVector,
                       lower_deflection::AbstractVector)
    out = KulfanParameters(copy(base.upper_weights), copy(base.lower_weights),
                           base.leading_edge_weight, base.TE_thickness)
    return deform_kulfan!(out, basis, base, upper_deflection, lower_deflection,
                          similar(basis.x))
end

"""
    deform_kulfan!(out, basis, base, upper_deflection, lower_deflection, residual)
        -> out

[`deform_kulfan`](@ref) written into the shape `out` already is, with `residual` as the
scratch [`chord_residual!`](@ref) fills — the form a live polar refreshes a panel's shape
with, since it neither allocates nor replaces the object the panel points at.
"""
function deform_kulfan!(out::KulfanParameters, basis::KulfanBasis,
                        base::KulfanParameters, upper_deflection::AbstractVector,
                        lower_deflection::AbstractVector, residual::AbstractVector)
    length(base.upper_weights) == basis.n_weights || throw(ArgumentError(
        "KulfanBasis has $(basis.n_weights) weights, airfoil has " *
        "$(length(base.upper_weights))."))
    (length(upper_deflection) == length(basis.x) &&
     length(lower_deflection) == length(basis.x)) || throw(ArgumentError(
        "Deflections must be sampled on the basis' $(length(basis.x)) stations."))
    out.leading_edge_weight = base.leading_edge_weight
    out.TE_thickness = base.TE_thickness
    for (weights, base_weights, deflection) in
            ((out.upper_weights, base.upper_weights, upper_deflection),
             (out.lower_weights, base.lower_weights, lower_deflection))
        chord_residual!(residual, basis, deflection)
        mul!(weights, basis.projection, residual)
        weights .+= base_weights
    end
    return out
end

"""
    chord_residual(basis, deflection) -> Vector

The part of a deflection the CST basis can represent. `C(x)` vanishes at both chord
ends, so the basis can put neither the leading nor the trailing edge off the chord
line: a deflection that does not end at zero is asking for a chord **rotation and
translation**, not a camber change. Projecting it anyway is not merely inexact, it is
unstable — `pinv` answers an unrepresentable end displacement with weights an order of
magnitude past the ones it is correcting, and the airfoil that comes back is not one.

Removes the straight line through the deflection's own endpoints, which
[`chord_line`](@ref) returns, and gives back what is left.
"""
chord_residual(basis::KulfanBasis, deflection::AbstractVector) =
    chord_residual!(similar(basis.x, number_type(deflection)), basis, deflection)

"""
    chord_residual!(residual, basis, deflection) -> residual

[`chord_residual`](@ref) written into storage the caller owns.
"""
function chord_residual!(residual::AbstractVector, basis::KulfanBasis,
                         deflection::AbstractVector)
    remove_chord_line!(residual, basis, deflection)
    return residual
end

"""
    chord_line(basis, deflection) -> (offset, slope)

The straight line through a deflection's own endpoints, both over chord: `offset` moves
the leading edge and `slope` is the chord rotation `atan(slope)` [rad] the caller owes
its angle of attack, when the frame it measured the deflection in has not already
absorbed it. It is the part [`chord_residual`](@ref) removes.
"""
chord_line(basis::KulfanBasis, deflection::AbstractVector) =
    remove_chord_line!(similar(basis.x, number_type(deflection)), basis, deflection)

"""
    remove_chord_line!(residual, basis, deflection) -> (offset, slope)

Fill `residual` with [`chord_residual`](@ref) and return the [`chord_line`](@ref) removed.
"""
function remove_chord_line!(residual::AbstractVector, basis::KulfanBasis,
                            deflection::AbstractVector)
    length(deflection) == length(residual) == length(basis.x) || throw(ArgumentError(
        "Deflection must be sampled on the basis' $(length(basis.x)) stations."))
    T = number_type(deflection)
    offset, slope = zeros(MMatrix{1, slab_count(T)}), zeros(MMatrix{1, slab_count(T)})
    written = dense(T, residual)
    checked_input(@ccall library.vsm_chord_line(length(basis.x)::Cint,
        directions_of(T)::Directions, basis.x::Ptr{Cdouble},
        dense(T, deflection)::Ptr{Cdouble}, offset::Ptr{Cdouble}, slope::Ptr{Cdouble},
        written::Ptr{Cdouble})::Cint)
    write_back!(T, residual, written)
    return (packed_number(T, offset, 1), packed_number(T, slope, 1))
end

deform_kulfan(basis::KulfanBasis, base::KulfanParameters,
              camber::AbstractVector) = deform_kulfan(basis, base, camber, camber)

deform_kulfan!(out::KulfanParameters, basis::KulfanBasis, base::KulfanParameters,
               camber::AbstractVector, residual::AbstractVector) =
    deform_kulfan!(out, basis, base, camber, camber, residual)

"""
    control_point_deflection(basis, fractions, deflections) -> Vector

Resample a deflection given at arbitrary chord `fractions` onto `basis.x`, by linear
interpolation, held flat outside the sampled range. This is the generic bridge from
control points — beam nodes now, membrane nodes later — to the CST basis: the caller
only has to say where along the chord each point sits and how far off the chord line it
moved, both normalized by the local chord.

`fractions` need not be sorted, but must not repeat a station.
"""
function control_point_deflection(basis::KulfanBasis, fractions::AbstractVector,
                                  deflections::AbstractVector)
    length(fractions) == length(deflections) || throw(ArgumentError(
        "control_point_deflection: $(length(fractions)) fractions for " *
        "$(length(deflections)) deflections."))
    T, n_stations = number_type(fractions, deflections), length(basis.x)
    isempty(fractions) && return zeros(T, n_stations)
    resampled = empty_pack(T, n_stations)
    checked_input(@ccall library.vsm_resample_deflection(length(fractions)::Cint,
        directions_of(T)::Directions, dense(T, fractions)::Ptr{Cdouble},
        dense(T, deflections)::Ptr{Cdouble}, n_stations::Cint, basis.x::Ptr{Cdouble},
        resampled::Ptr{Cdouble})::Cint)
    return unpack!(Vector{T}(undef, n_stations), resampled)
end
