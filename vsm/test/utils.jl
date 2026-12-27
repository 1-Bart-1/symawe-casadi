using LinearAlgebra
using VortexStepMethod

include("thesis_oriol_cayon.jl")

"""
Create an array with cosine spacing, from min to max values, with n points
"""
function cosspace(min_val::Real, max_val::Real, n_points::Int)
    mean_val = (max_val + min_val) / 2
    amp = (max_val - min_val) / 2
    return mean_val .+ amp .* cos.(range(π, 0, length=n_points))
end

"""
Generate 3D coordinates of a rectangular wing with twist and dihedral.

# Arguments
- `chord`: Chord lengths of wing panels
- `span::Float64`: Total wing span
- `theta`: Twist angles in radians
- `beta`: Dihedral angles in radians
- `N::Int`: Number of spanwise panels
- `dist::String`: Distribution type ("cos" or "lin")

# Returns
- `coord::Matrix{Float64}`: 2N×3 matrix of coordinates
"""
function generate_coordinates_rect_wing(chord, span, theta, beta, N, dist)
    coord = zeros(2 * N, 3)
    span_points = if dist == "cos"
        cosspace(-span/2, span/2, N)
    elseif dist == "lin"
        range(-span/2, span/2, length=N)
    else
        error("Unknown distribution type: $dist")
    end

    for i in 1:N
        coord[2i-1, :] = [
            -0 * chord[i] * cos(theta[i]),
            span_points[i],
            0 * chord[i] * sin(theta[i]) - abs(span_points[i] * sin(beta[i]))
        ]
        coord[2i, :] = [
            1 * chord[i] * cos(theta[i]),
            span_points[i],
            -1 * chord[i] * sin(theta[i]) - abs(span_points[i] * sin(beta[i]))
        ]
    end
    return coord
end

"""
Generate 3D coordinates of a curved wing.

# Arguments
- `chord::Float64`: Wing chord
- `span::Float64`: Wing span
- `theta::Float64`: Angular extent of curvature (radians)
- `R::Float64`: Radius of curvature
- `N::Int`: Number of spanwise panels
- `dist::String`: Distribution type ("cos", "lin", or "cos2")

# Returns
- `coord::Matrix{Float64}`: 2N×3 matrix of coordinates
"""
function generate_coordinates_curved_wing(chord, span, theta, R, N, dist)
    coord = zeros(2 * N, 3)
    theta_points = if dist == "cos"
        cosspace(-theta, theta, N)
    elseif dist == "lin"
        range(-theta, theta, length=N)
    elseif dist == "cos2"
        theta1 = cosspace(-theta, -theta/N/10, div(N,2))
        theta2 = cosspace(theta/N/10, theta, div(N,2))
        vcat(theta1, theta2)
    else
        error("Unknown distribution type: $dist")
    end

    for i in 1:N
        coord[2i-1, :] = [0, R * sin(theta_points[i]), R * cos(theta_points[i])]
        coord[2i, :] = [chord, R * sin(theta_points[i]), R * cos(theta_points[i])]
    end
    return coord
end

"""
Generate 3D coordinates of an elliptical wing.

# Arguments
- `max_chord::Float64`: Maximum chord length
- `span::Float64`: Wing span
- `N::Int`: Number of spanwise panels
- `dist::String`: Distribution type ("cos" or "lin")

# Returns
- `coord::Matrix{Float64}`: 2N×3 matrix of coordinates
"""
function generate_coordinates_el_wing(max_chord, span, N, dist)
    coord = zeros(2 * N, 3)
    start = span * 1e-5
    y_arr = if dist == "cos"
        cosspace(-span/2 + start, span/2 - start, N)
    elseif dist == "lin"
        range(-span/2 + start, span/2 - start, length=N)
    else
        error("Unknown distribution type: $dist")
    end

    c_arr = 2 .* sqrt.(1 .- (y_arr ./ (span/2)).^2) .* max_chord/2

    for i in 1:N
        coord[2i-1, :] = [-0.25 * c_arr[i], y_arr[i], 0]
        coord[2i, :] = [0.75 * c_arr[i], y_arr[i], 0]
    end
    return coord
end

"""
Flip created coordinates in pairs.

Takes a matrix of coordinates and flips the order of coordinate pairs while maintaining
the pairing relationship.

# Arguments
- `coord::Matrix{Float64}`: Matrix of coordinates (2N×3)

# Returns
- `Matrix{Float64}`: Flipped coordinate matrix with same shape as input
"""
function flip_created_coord_in_pairs(coord::Matrix{Float64})
    n_pairs = size(coord, 1) ÷ 2
    reshaped = reshape(coord, (2, n_pairs, 3))
    flipped = reverse(reshaped, dims=2)     
    return reshape(flipped, (2*n_pairs, 3))     
end

"""
    swept_wing(n_panels; kwargs...)

A swept, tapered, twisted wing with anhedral, whose polars are not linear in the angle.
"""
function swept_wing(n_panels; kwargs...)
    alphas = deg2rad.(collect(-20.0:2.0:30.0))
    polar = (alphas, 2π .* sin.(alphas) .* cos.(alphas), 0.01 .+ 0.1 .* alphas .^ 2,
        -0.05 .+ 0.02 .* alphas)
    wing = Wing(n_panels; kwargs...)
    for y in (5.0, 2.0, 0.0, -2.0, -5.0)
        leading_edge = [0.3abs(y), y, -0.015y^2]
        add_section!(wing, leading_edge, leading_edge .+ [1.5 - 0.1abs(y), 0.0, 0.02abs(y)],
            POLAR_VECTORS, polar)
    end
    refine!(wing)
    return wing
end
