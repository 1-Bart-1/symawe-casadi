"""
    lei_poly_coeffs(tube_diameter, camber) -> (cl_coeffs, cd_coeffs, cm_coeffs)

Breukels leading-edge-inflatable α-polynomial coefficients (α in **degrees**) for a
section with normalized `tube_diameter` and `camber`. `cl_coeffs` is a cubic (4
coefficients), `cd_coeffs`/`cm_coeffs` are quadratic (3), each in ascending order
(constant term first), ready to pass straight to `evalpoly`. Feed the result to a core
`POLY` section as `aero_data = (cl_coeffs, cd_coeffs, cm_coeffs)`.
"""
function lei_poly_coeffs(tube_diameter, camber)
    per_radian = zeros(4, 3)
    checked_input(@ccall library.vsm_breukels_polynomial(tube_diameter::Cdouble,
        camber::Cdouble, per_radian::Ptr{Cdouble})::Cint)
    per_degree = per_radian .* deg2rad(1) .^ (0:3)
    return per_degree[:, 1], per_degree[1:3, 2], per_degree[1:3, 3]
end
