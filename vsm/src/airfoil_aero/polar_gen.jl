
const KINEMATIC_VISCOSITY = 1.460e-5 # [m²/s] for the atmosphere at sea level.
                                     # see: https://en.wikipedia.org/wiki/Reynolds_number

"""
    turn_trailing_edge!(angle, x, y, lower_turn, upper_turn, crease_frac;
        thickness_frac=nothing)

Deflect airfoil trailing edge by rotating coordinates behind the crease line.
Positive angle deflects downward.

The pivot's through-thickness location is set by `thickness_frac` (0 = bottom
surface, 0.5 = mid, 1 = top): `y_pivot = lower_turn + thickness_frac*(upper_turn -
lower_turn)`. When `thickness_frac` is given, points are only rotated (no crease
cleanup) — intended for a following Kulfan refit that wraps the crease robustly.
When `thickness_frac === nothing` (legacy), the pivot is the top surface for
downward deflection and the bottom for upward, and folded-over crease points are
removed and the band averaged so the coordinates stay XFoil-paneable.
"""
function turn_trailing_edge!(angle, x, y, lower_turn, upper_turn, crease_frac;
                             thickness_frac=nothing)
    turn_distance = upper_turn - lower_turn
    cleans_crease = thickness_frac === nothing
    thickness = cleans_crease ? (angle > 0) : thickness_frac
    x_before, y_before = cleans_crease ? (copy(x), copy(y)) : (x, y)
    hinge_y = lower_turn + thickness * turn_distance
    T = number_type(x, y, angle, crease_frac, hinge_y)
    turned_x, turned_y = dense(T, x), dense(T, y)
    checked_input(@ccall library.vsm_turn_trailing_edge(same_length(x, y)::Cint,
        directions_of(T)::Directions, turned_x::Ptr{Cdouble}, turned_y::Ptr{Cdouble},
        pack(T, angle)::Ptr{Cdouble}, pack(T, crease_frac)::Ptr{Cdouble},
        pack(T, hinge_y)::Ptr{Cdouble})::Cint)
    write_back!(T, x, turned_x)
    write_back!(T, y, turned_y)
    cleans_crease || return nothing

    flap_sign = angle > 0 ? 1 : -1
    smoothed, folded = Int[], Int[]
    for i in eachindex(x)
        to_crease = x_before[i] - crease_frac
        if abs(to_crease) < turn_distance && flap_sign * y_before[i] > 0
            push!(smoothed, i)
        elseif flap_sign * y_before[i] < 0 && -turn_distance < to_crease < 0
            push!(folded, i)
        end
        is_inside = angle > 0 ? y[i] > lower_turn : y[i] < upper_turn
        if to_crease > 0 && x[i] < crease_frac - turn_distance / 2 && is_inside
            push!(folded, i)
        end
    end
    first_smoothed, last_smoothed = extrema(smoothed)
    for i in smoothed
        window = min(i - first_smoothed + 1, last_smoothed - i + 1)
        x[i] = mean(x[i-window:i+window])
    end
    deleteat!(x, folded)
    deleteat!(y, folded)
    return nothing
end

"""
    get_lower_upper(x, y, crease_frac) -> (lower, upper)

Heights of the lower and upper surfaces of the contour `(x, y)` at the chord station
`x = crease_frac`: the lowest and highest crossing of that vertical line with the
segments between consecutive points, not including the one from the last point back
to the first. Throws an `ArgumentError` when the contour crosses it fewer than twice.
"""
function get_lower_upper(x, y, crease_frac)
    T = number_type(x, y, crease_frac)
    lower, upper = empty_pack(T, 1), empty_pack(T, 1)
    checked_input(@ccall library.vsm_surface_heights(same_length(x, y)::Cint,
        directions_of(T)::Directions, dense(T, x)::Ptr{Cdouble}, dense(T, y)::Ptr{Cdouble},
        pack(T, crease_frac)::Ptr{Cdouble}, lower::Ptr{Cdouble}, upper::Ptr{Cdouble})::Cint)
    return packed_number(T, lower, 1), packed_number(T, upper, 1)
end
