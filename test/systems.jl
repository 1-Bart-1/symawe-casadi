# The systems, documents and wing that both test suites use.

v3_path(name) = joinpath(@__DIR__, "..", "tests", "data", "v3", name)
unzipped(name) = read(`gzip -dc $(v3_path(name))`, String)
document(name) = read(v3_path(name), String)

v3_system() = System(document("v3_structure.yml"), document("v3_settings.yml");
                     conditions=unzipped("v3_conditions.json.gz"))

v3_beam_system() = read_system(v3_path("v3_beam_structure.yml"), v3_path("v3_settings.yml"))

"""A weight on a line below a fixed point, with any further `tables` of the document."""
hanging_line(tables="") = System("""
    materials: {headers: [name, law, parameters],
                data: [[line, linear, {density: 724.0, youngs_modulus: 8.0e+9}]]}
    points: {headers: [name, fixed, pos_ENU, extra_mass],
             data: [[top, true, [0, 0, 10], 0], [end, false, [0, 0, 8.99], 5]]}
    segments: {headers: [name, points, rest_length, diameter, material],
               data: [[line, [top, end], 1.0, 0.004, line]]}
    """ * tables, document("v3_settings.yml"))

"""A rectangular wing of 16 panels, 10 m by 1 m, with its section edges and its inflow."""
function flat_wing()
    alpha = collect(-0.5:0.1:0.5)
    n = 16
    polar(line) = repeat(reshape(line, 1, :), n)
    wing = Wing(alpha, polar(2π .* alpha), polar(fill(0.01, length(alpha))),
                polar(zero(alpha)))
    le = reduce(hcat, [0.0, y, 0.0] for y in range(5, -5, n + 1))
    return wing, le, le .+ [1.0, 0, 0], repeat([10.0, 0, 1.0], 1, n)
end
