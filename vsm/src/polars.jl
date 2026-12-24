
"""
    interpolate_matrix_nans!(matrix::Matrix{Float64}; prn=true)

Replace each `NaN` in a matrix by the mean of its nearest neighbours that are numbers,
weighted by the inverse of their distance; what is filled in counts as a number for the
next. With `prn`, says how many there were.
"""
function interpolate_matrix_nans!(matrix::Matrix{Float64}; prn=true)
    rows, cols = size(matrix)
    n_filled = Ref{Cint}(0)
    checked(@ccall(library.vsm_fill_nans(1::Cint, rows::Cint, cols::Cint,
        matrix::Ptr{Cdouble}, n_filled::Ptr{Cint})::Cint), ArgumentError)
    n_filled[] > 0 && prn && @info "Removed $(n_filled[]) NaNs from the matrix."
    return matrix
end

"""
    read_aero_matrix(filepath::AbstractString)
        -> (Matrix{Float64}, Vector{Float64}, Vector{Float64})

Read an aerodynamic coefficient matrix from CSV with angle labels.
Returns the coefficient matrix and corresponding angle ranges.

# Returns
- `matrix`: Matrix of aerodynamic coefficients
- `alpha_range`: Vector of angle of attack values in radians
- `delta_range`: Vector of flap deflection angles in radians
"""
function read_aero_matrix(filepath::AbstractString)
    lines = readlines(String(filepath))
    
    # Parse header to get delta values
    header = split(lines[1], ',')
    delta_values = map(header[2:end]) do δ_str
        # Extract number between "δ=" and "°"
        m = match(r"δ=(-?\d+\.?\d*)°", δ_str)
        m === nothing && throw(ArgumentError("Invalid delta header entry: $δ_str"))
        δ_cap = m.captures[1]
        (δ_cap isa AbstractString) ||
            throw(ArgumentError("Missing delta value in header entry: $δ_str"))
        deg2rad(parse(Float64, String(δ_cap)))
    end
    
    # Initialize matrix
    n_rows = length(lines) - 1  # Subtract header
    n_cols = length(delta_values)
    matrix = zeros(n_rows, n_cols)
    alpha_values = zeros(n_rows)
    
    # Parse data rows
    for (i, line) in enumerate(lines[2:end])
        entries = split(line, ',')
        # Extract alpha value
        m = match(r"α=(-?\d+\.?\d*)°", entries[1])
        m === nothing && throw(ArgumentError("Invalid alpha row entry: $(entries[1])"))
        α_cap = m.captures[1]
        (α_cap isa AbstractString) ||
            throw(ArgumentError("Missing alpha value in row entry: $(entries[1])"))
        alpha_values[i] = deg2rad(parse(Float64, String(α_cap)))
        # Parse coefficient values
        matrix[i,:] .= parse.(Float64, entries[2:end])
    end
    
    return matrix, alpha_values, delta_values
end
