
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
