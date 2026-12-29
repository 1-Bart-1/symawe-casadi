# The airfoils of the compiled solver, `include/vsm_airfoil.h`. An airfoil is one column of
# numbers there: the weights of the upper surface, those of the lower one, the weight of the
# leading edge and the thickness of the trailing edge.

"The weights per surface of the airfoils NeuralFoil takes."
const NEURALFOIL_WEIGHTS = 8

"The chord from the foremost to the rearmost node of a contour."
const FOREMOST_TO_REAREST = Cint(0)

"""
    checked_input(status)

Throw an `ArgumentError` with what the library reports of a call that returned the `status`
of a failure.
"""
checked_input(status) = checked(status, ArgumentError)

"""`struct vsm_shrink_wrap_settings`."""
struct ShrinkWrapSettings
    clearance::Cdouble
    min_concave_radius::Cdouble
    min_clearance::Cdouble
    curvature_weight::Cdouble
    n_points::Cint
end

"""`struct vsm_deflection_settings`."""
struct DeflectionSettings
    crease_frac::Cdouble
    thickness_frac::Cdouble
    flip_thickness_neg::Cint
end

"""`struct vsm_airfoil_flow`."""
struct AirfoilFlowPointers
    alpha::Ptr{Cdouble}
    reynolds::Ptr{Cdouble}
    n_crit::Ptr{Cdouble}
    xtr_upper::Ptr{Cdouble}
    xtr_lower::Ptr{Cdouble}
end

"""`struct vsm_airfoil_response`."""
struct AirfoilResponsePointers
    cl::Ptr{Cdouble}
    cd::Ptr{Cdouble}
    cm::Ptr{Cdouble}
    confidence::Ptr{Cdouble}
    xtr_upper::Ptr{Cdouble}
    xtr_lower::Ptr{Cdouble}
    theta_upper::Ptr{Cdouble}
    theta_lower::Ptr{Cdouble}
    shape_factor_upper::Ptr{Cdouble}
    shape_factor_lower::Ptr{Cdouble}
    edge_velocity_upper::Ptr{Cdouble}
    edge_velocity_lower::Ptr{Cdouble}
end

"""
    same_length(arrays...) -> Int

The length the `arrays` share, or a `DimensionMismatch`.
"""
function same_length(arrays...)
    count = length(first(arrays))
    all(array -> length(array) == count, arrays) || throw(DimensionMismatch(
        "arrays of $(join(map(length, arrays), ", ")) numbers where all have as many"))
    return count
end

"""
    dense(array)

`array` itself where the library can work in its memory, otherwise its numbers in a new
`Array{Float64}`.
"""
dense(array::StridedVector{Float64}) =
    stride(array, 1) == 1 ? array : collect(array)
dense(array) = collect(Float64, array)

"""
    dense(T, array)

The numbers of `array` as the library takes them with the directions of `T`, in the memory
of `array` where that is possible.
"""
dense(::Type{Float64}, array) = dense(array)
dense(::Type{T}, array) where {T} = pack(T, array)

"The type of number that holds the derivatives of all the `numbers`, arrays or not."
number_type(numbers...) = promote_type(Float64, map(eltype, numbers)...)

"""
    write_back!(T, array, written)

Copy the numbers of type `T` that the library wrote to `written`, the [`dense`](@ref) form
of `array`, to `array`.
"""
function write_back!(::Type{T}, array, written) where {T}
    array === written && return array
    for (place, i) in zip(eachindex(array), axes(written, 1))
        array[place] = packed_number(T, written, i)
    end
    return array
end

"""
    write_airfoil!(numbers, column, params::KulfanParameters)

Fill a `column` of `numbers` with an airfoil as the library takes it.
"""
function write_airfoil!(numbers::AbstractMatrix, column, params::KulfanParameters)
    n_weights = same_length(params.upper_weights, params.lower_weights)
    2n_weights + 2 == size(numbers, 1) || throw(ArgumentError(
        "an airfoil of $n_weights weights per surface where " *
        "$((size(numbers, 1) - 2) ÷ 2) are taken"))
    for i in 1:n_weights
        numbers[i, column] = params.upper_weights[i]
        numbers[n_weights + i, column] = params.lower_weights[i]
    end
    numbers[2n_weights + 1, column] = params.leading_edge_weight
    numbers[2n_weights + 2, column] = params.TE_thickness
    return numbers
end

"The airfoil in a `column` that [`write_airfoil!`](@ref) fills."
function read_airfoil(numbers::AbstractMatrix, column)
    n_weights = (size(numbers, 1) - 2) ÷ 2
    params = KulfanParameters(zeros(n_weights), zeros(n_weights), 0.0, 0.0)
    return read_airfoil!(params, numbers, column)
end

"Set `params` to the airfoil in a `column`, as [`read_airfoil`](@ref) gives it."
function read_airfoil!(params::KulfanParameters, numbers::AbstractMatrix, column)
    n_weights = length(params.upper_weights)
    params.upper_weights .= view(numbers, 1:n_weights, column)
    params.lower_weights .= view(numbers, (n_weights + 1):2n_weights, column)
    params.leading_edge_weight = numbers[2n_weights + 1, column]
    params.TE_thickness = numbers[2n_weights + 2, column]
    return params
end
