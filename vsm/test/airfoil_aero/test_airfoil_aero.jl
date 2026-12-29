using Test
using ForwardDiff
using LinearAlgebra
using Logging
using VortexStepMethod.AirfoilAero
import VortexStepMethod
using VortexStepMethod.AirfoilAero: KulfanParameters, LeastSquaresFit, ShrinkWrap,
                       shrink_wrap, fit_kulfan_parameters, kulfan_to_coordinates,
                       contour_shape_matrix, crossing_panels
using VortexStepMethod: SectionAero, section_surface, read_section_aero
using VortexStepMethod.AirfoilAero: write_section_aero, write_aero_matrix
using VortexStepMethod: load_polar_data

@testset "a fit to stations crowded into a narrow band warns" begin
    spread = (1 .- cos.(range(0, pi, 121))) ./ 2
    crowded = vcat(0.0, range(0.30, 0.31, 118), 1.0)
    surface(weights, xs) = contour_shape_matrix(xs, 8) * weights
    y_upper = surface(fill(0.2, 8), crowded) .+ 0.005 .* sin.(40pi .* crowded)
    y_lower = surface(fill(-0.1, 8), spread)
    @test_logs (:warn, r"dropped \d+ of \d+ singular values") fit_kulfan_parameters(
        vcat(reverse(crowded), spread[2:end]), vcat(reverse(y_upper), y_lower[2:end]))

    y_spread = vcat(reverse(surface(fill(0.2, 8), spread)), y_lower[2:end])
    @test_logs fit_kulfan_parameters(vcat(reverse(spread), spread[2:end]), y_spread)
end

@testset "Polar matrix generation (create_2d_polars)" begin
    dat = joinpath(@__DIR__, "data", "test_airfoil.dat")
    alpha_range = deg2rad.(-2:1:2)
    delta_range = deg2rad.(-1:1:1)

    work = mktempdir()
    cl_path = joinpath(work, "cl.csv")
    cd_path = joinpath(work, "cd.csv")
    cm_path = joinpath(work, "cm.csv")
    create_2d_polars(; dat_path=dat, cl_polar_path=cl_path, cd_polar_path=cd_path,
        cm_polar_path=cm_path, wind_vel=15.0, area=20.0, width=8.0,
        crease_frac=0.75, alpha_range, delta_range,
        solver=NeuralFoilSolver(model_size="xlarge"))

    (a, d, cl, cd, cm), _ =
        VortexStepMethod.load_matrix_polar_data(cl_path, cd_path, cm_path)
    @test size(cl) == (length(alpha_range), length(delta_range))
    @test a ≈ collect(alpha_range)
    @test d ≈ collect(delta_range)
    @test all(isfinite, cl)
    @test maximum(abs.(cl[end, :] .- cl[1, :])) > 0.1
    @test maximum(abs.(cl[:, end] .- cl[:, 1])) > 0.02

    @test all(x -> x > 0, cd)

    @test size(cm) == (length(alpha_range), length(delta_range))
end

@testset "lei_poly_coeffs matches the Breukels regression, constant term first" begin
    # Output of awegroup/Vortex-Step-Method's Breukels regression, reversed to ascending.
    cl, cd, cm = lei_poly_coeffs(0.07, 0.095)
    @test cl ≈ [0.15094825372, 0.18514483, -0.0006447182835, -0.0002730971205]
    @test cd ≈ [0.04299816935, 0.0, 0.0003277967595]
    @test cm ≈ [0.10077325005, 0.0, -0.00550797845]
end

@testset "SectionAero table round-trip and interpolation" begin
    alpha_range = deg2rad.([-5.0, 0.0, 5.0, 10.0])
    delta_range = deg2rad.([-3.0, 0.0, 3.0])
    xc = [1.0, 0.5, 0.0, 0.5, 1.0]
    yc = [0.0, 0.06, 0.0, -0.04, 0.0]
    n_node = length(xc)
    x = repeat(xc, 1, length(delta_range))
    y = repeat(yc, 1, length(delta_range))
    val(i, ia, jd) = 100i + 10ia + jd
    cp = [float(val(i, ia, jd)) for i in 1:n_node,
          ia in eachindex(alpha_range), jd in eachindex(delta_range)]
    cf = cp ./ 1000
    aero = SectionAero(alpha_range, delta_range, x, y, cp, cf)

    prefix = joinpath(mktempdir(), "af")
    dat, cp_csv, cf_csv = write_section_aero(prefix, aero)
    back = read_section_aero(dat, cp_csv, cf_csv)
    xb, yb, cpb, cfb = section_surface(back, alpha_range[2], delta_range[1])
    @test isapprox(xb, xc; atol=1e-6)           # contour via .dat (8-decimal)
    @test isapprox(yb, yc; atol=1e-6)
    @test cpb ≈ cp[:, 2, 1]
    @test cfb ≈ cf[:, 2, 1]
    @test read_section_aero("no.dat", "no_cp.csv", "no_cf.csv") === nothing

    _, _, cpa, _ = section_surface(aero, alpha_range[3], delta_range[2])
    @test cpa ≈ cp[:, 3, 2]

    dat_a, cp_arrow, cf_arrow = write_section_aero(prefix, aero; table_format=:arrow)
    @test endswith(cp_arrow, ".arrow") && endswith(cf_arrow, ".arrow")
    arrow = read_section_aero(dat_a, cp_arrow, cf_arrow)
    @test arrow.alpha_range == back.alpha_range
    @test arrow.delta_range == back.delta_range
    @test isequal(arrow.cp, back.cp)
    @test isequal(arrow.cf, back.cf)
    @test_throws ArgumentError write_section_aero(prefix, aero; table_format=:parquet)
end

@testset "a deflection with no contour is neither written nor loaded as NaN" begin
    alpha_range = deg2rad.([-5.0, 0.0, 5.0])
    delta_range = deg2rad.([0.0, 1.0])
    xc = [1.0, 0.5, 0.0, 0.5, 1.0]
    yc = [0.0, 0.06, 0.0, -0.04, 0.0]
    n_node = length(xc)
    cp = [float(100i + 10ia + jd) for i in 1:n_node,
          ia in eachindex(alpha_range), jd in eachindex(delta_range)]
    aero = SectionAero(alpha_range, delta_range, hcat(xc, fill(NaN, n_node)),
                       hcat(yc, fill(NaN, n_node)), cp, cp ./ 1000)

    prefix = joinpath(mktempdir(), "af")
    dat, cp_csv, cf_csv = write_section_aero(prefix, aero)
    deflected = "$(prefix)_d1.dat"
    @test !isfile(deflected)
    @test isapprox(first(read_dat_coordinates(dat)), xc; atol=1e-6)
    @test (@test_logs (:warn,) read_section_aero(dat, cp_csv, cf_csv)) === nothing

    write_dat(deflected, "section", fill(NaN, n_node), fill(NaN, n_node))
    @test isempty(first(read_dat_coordinates(deflected)))
    @test (@test_logs (:warn,) read_section_aero(dat, cp_csv, cf_csv)) === nothing
end

@testset "generate_section_aero builds a surface table" begin
    truth = KulfanParameters(fill(0.15, 8), fill(-0.15, 8), 0.1, 0.0)
    alpha_range = deg2rad.(-4.0:2.0:4.0)
    delta_range = deg2rad.([0.0, 5.0])
    aero = generate_section_aero(NeuralFoilSolver(model_size="medium"), truth;
        alpha_range, delta_range, reynolds_number=5e5)
    @test aero isa SectionAero
    x, y, cp, cf = section_surface(aero, alpha_range[2], delta_range[1])
    @test length(cp) == size(aero.cp, 1)
    @test all(isfinite, cp) && all(isfinite, cf)
    @test all(cf .>= 0)

    _, _, cp_lo_a, _ = section_surface(aero, alpha_range[1], delta_range[1])
    _, _, cp_hi_a, _ = section_surface(aero, alpha_range[end], delta_range[1])
    @test maximum(abs.(cp_lo_a .- cp_hi_a)) > 0.1

    xdat, ydat = read_dat_coordinates(joinpath(@__DIR__, "data", "test_airfoil.dat"))
    aero2 = generate_section_aero(NeuralFoilSolver(model_size="medium"), xdat, ydat;
        alpha_range, delta_range=deg2rad.([0.0, 5.0]), reynolds_number=5e5)
    @test aero2 isa SectionAero
    @test size(aero2.cp, 1) > 0
end

@testset "deform_section node count is delta-independent" begin
    # A base whose paneling differs from shrink_wrap's fixed output (2·n_points-1)
    # must still come back at that same length for delta == 0, or a delta sweep
    # mixes lengths and generate_airfoil_aero NaN-s the delta == 0 column.
    sym = KulfanParameters(fill(0.15, 8), fill(-0.15, 8), 0.0, 0.0)
    xb, yb = kulfan_to_coordinates(sym)   # default paneling, != shrink_wrap output
    base = deform_section(xb, yb, 0.0; crease_frac=0.8)
    @test length(base.x) != length(xb)    # delta == 0 is re-wrapped, not passed through
    for d in (deg2rad(-5.0), deg2rad(5.0), deg2rad(15.0))
        def = deform_section(xb, yb, d; crease_frac=0.8)
        @test length(def.x) == length(base.x)
        @test length(def.y) == length(base.y)
    end
end

@testset "shrink_wrap warns when its contour crosses itself" begin
    x = collect(range(1.0, 0.0, 800))
    camber = 0.05 .* sin.(pi .* x) .+ 0.02 .* sin.(20pi .* x)
    loop(half) = (vcat(x, reverse(x)[2:end]),
                  vcat(camber .+ half, reverse(camber .- half)[2:end]))
    @test_logs (:warn, r"cross") match_mode=:any shrink_wrap(loop(1e-4)...,
                                                             ShrinkWrap(clearance=0.0))
    @test_logs min_level=Logging.Warn shrink_wrap(loop(1e-3)...,
                                                  ShrinkWrap(clearance=0.0))
end

@testset "generate_polar_from_coordinates POLAR_VECTORS sweep" begin
    x, y = read_dat_coordinates(joinpath(@__DIR__, "data", "test_airfoil.dat"))
    csv = joinpath(mktempdir(), "polar.csv")
    sols = generate_polar_from_coordinates(x, y, csv;
        Re=5e5, alpha_range=-4:2:4, solver=NeuralFoilSolver(model_size="medium"))
    @test sols isa AbstractVector
    @test isfile(csv)
    header = lowercase(readline(csv))
    @test occursin("alpha", header)
    @test !occursin("delta", header)
end

@testset "a Cd deflection response under 1e-4 survives the polar CSV round-trip" begin
    alpha_range = deg2rad.(-5:5:15)
    delta_range = deg2rad.(-3:3:3)
    cl = [0.1 * a + 0.03 * d for a in -5:5:15, d in -3:3:3]
    cd = [0.0093 + 2e-4 * a + 2e-5 * d for a in -5:5:15, d in -3:3:3]
    cm = [0.06 - 0.01 * d for a in -5:5:15, d in -3:3:3]
    work = mktempdir()

    matrix_csv = write_polar_matrix(joinpath(work, "matrix.csv"), alpha_range,
                                        delta_range, cl, cd, cm)
    (alphas, deltas, cl_back, cd_back, cm_back), model = load_polar_data(matrix_csv)
    @test model == VortexStepMethod.POLAR_MATRICES
    @test alphas == alpha_range && deltas == delta_range
    @test cl_back ≈ cl && cd_back ≈ cd && cm_back ≈ cm

    sols = [SectionSolution(alpha_range[i], cl[i, 1], cd[i, 1], cm[i, 1], 1.0,
                            Float64[], Float64[], Float64[], Float64[])
            for i in eachindex(alpha_range)]
    vectors_csv = write_polar(joinpath(work, "vectors.csv"), sols)
    (alphas, _, cd_vec, _), _ = load_polar_data(vectors_csv)
    @test alphas == alpha_range
    @test cd_vec ≈ cd[:, 1]

    result = AirfoilAero.NeuralFoilResult(collect(-5.0:5:15), cl[:, 1], cd[:, 1], cm[:, 1],
                                          ones(5))
    neuralfoil_csv = write_polar(joinpath(work, "neuralfoil.csv"), result)
    (alphas, _, cd_vec, _), _ = load_polar_data(neuralfoil_csv)
    @test alphas == alpha_range
    @test cd_vec ≈ cd[:, 1]

    labelled_csv = write_aero_matrix(joinpath(work, "cd.csv"), cd, collect(alpha_range),
                                     collect(delta_range), "C_d")
    (_, _, cd_back), _ =
        VortexStepMethod.load_matrix_polar_data(labelled_csv, labelled_csv, labelled_csv)
    @test cd_back ≈ cd
end

@testset "an .arrow polar is an Arrow table that loads like its CSV twin" begin
    alpha_range = deg2rad.(-5:5:15)
    delta_range = deg2rad.(-3:3:3)
    cl = [0.1 * a + 0.03 * d for a in -5:5:15, d in -3:3:3]
    cd = [0.0093 + 2e-4 * a + 2e-5 * d for a in -5:5:15, d in -3:3:3]
    cm = [0.06 - 0.01 * d for a in -5:5:15, d in -3:3:3]
    sols = [SectionSolution(alpha_range[i], cl[i, 1], cd[i, 1], cm[i, 1], 1.0,
                            Float64[], Float64[], Float64[], Float64[])
            for i in eachindex(alpha_range)]
    result = AirfoilAero.NeuralFoilResult(collect(-5.0:5:15), cl[:, 1], cd[:, 1],
                                          cm[:, 1], ones(5))
    writers = Dict(
        "matrix" => (path -> write_polar_matrix(path, alpha_range, delta_range,
                                                    cl, cd, cm), ["Cl", "Cd", "Cm"]),
        "vectors" => (path -> write_polar(path, sols), ["Cd", "Cs", "Cl", "Cm"]),
        "neuralfoil" => (path -> write_polar(path, result), ["Cd", "Cs", "Cl", "Cm"]))
    work = mktempdir()
    for (name, (write_table, expected_columns)) in writers
        csv = write_table(joinpath(work, "$name.csv"))
        arrow = write_table(joinpath(work, "$name.arrow"))
        table = VortexStepMethod.Arrow.Table(read(arrow))
        @test VortexStepMethod.Arrow.getmetadata(table)["columns"] ==
              join(expected_columns, ",")
        converted = VortexStepMethod.convert_node_table(csv,
                                                        joinpath(work, "c_$name.arrow"))
        csv_data, csv_model = load_polar_data(csv)
        for (data, model) in (load_polar_data(arrow), load_polar_data(converted))
            @test model == csv_model
            @test data[1] == csv_data[1]
            @test all(map(≈, data, csv_data))
        end
        _, _, _, columns = VortexStepMethod.read_node_table(converted)
        @test columns == expected_columns
    end
    (_, _, _, cd_back, _), model = load_polar_data(joinpath(work, "matrix.arrow"))
    @test model == VortexStepMethod.POLAR_MATRICES
    @test cd_back ≈ cd
end

@testset "an Arrow node table written before named columns still reads" begin
    path = joinpath(mktempdir(), "legacy_cp.arrow")
    VortexStepMethod.Arrow.write(path, (alpha=[-5.0, 5.0], delta=[0.0, 0.0],
                                        values=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    alpha, delta, values, columns = VortexStepMethod.read_node_table(path)
    @test alpha ≈ deg2rad.([-5.0, 5.0]) && delta == [0.0, 0.0]
    @test values == [1.0 2.0 3.0; 4.0 5.0 6.0]
    @test columns == ["n0", "n1", "n2"]
end

@testset "turn_trailing_edge! legacy crease cleanup" begin
    x, y = read_dat_coordinates(joinpath(@__DIR__, "data", "test_airfoil.dat"))
    crease_frac = 0.7
    for angle in (deg2rad(10.0), deg2rad(-10.0))
        xd, yd = collect(float.(x)), collect(float.(y))
        lower, upper = get_lower_upper(xd, yd, crease_frac)
        @test lower < upper
        n0 = length(xd)
        turn_trailing_edge!(angle, xd, yd, lower, upper, crease_frac)
        @test length(xd) == length(yd)
        @test length(xd) <= n0
        @test all(isfinite, xd) && all(isfinite, yd)
    end
end

@testset "load_neuralfoil_model missing weights errors" begin
    @test_throws ErrorException load_neuralfoil_model("nonexistent_size")

    weights_dir = joinpath(pkgdir(VortexStepMethod), "data", "neuralfoil")
    partial = mktempdir()
    cp(joinpath(weights_dir, "nn-medium.npz"), joinpath(partial, "nn-medium.npz"))
    @test_throws ErrorException load_neuralfoil_model("medium"; weights_dir=partial)
end

@testset "load_neuralfoil_model from several tasks at once" begin
    # A weights_dir no other test has loaded, so every task finds the cache cold
    weights_dir = joinpath(pkgdir(VortexStepMethod), "data", "neuralfoil")
    cold = mktempdir()
    for file in ("nn-xxsmall.npz", "scaled_input_distribution.npz")
        cp(joinpath(weights_dir, file), joinpath(cold, file))
    end
    tasks = [Threads.@spawn load_neuralfoil_model("xxsmall"; weights_dir=cold) for _ in 1:8]
    models = fetch.(tasks)
    @test all(model -> model === models[1], models)
end

@testset "generate_airfoils fits the wrapped contour it is handed" begin
    x_raw, y_raw = read_dat_coordinates(joinpath(@__DIR__, "data", "test_airfoil.dat"))
    x_fit, y_fit = shrink_wrap(x_raw, y_raw, ShrinkWrap(clearance=0.0))
    _, fitted_y = kulfan_to_coordinates(
        fit_kulfan_parameters(x_fit, y_fit, LeastSquaresFit()))
    out = mktempdir()
    _, ok = generate_airfoils([(; id=1, x_fit, y_fit, x_raw, y_raw)], out;
        Re=5e5, alpha_range=-2:2:2,
        aero_solver=NeuralFoilSolver(model_size="medium"), verbose=false)
    @test ok == [1]
    _, written_y = read_dat_coordinates(joinpath(out, "airfoils", "1.dat"))
    # A second shrink wrap inflates the section by its clearance, 0.006 — 60x this bound.
    @test maximum(abs, collect(extrema(written_y)) .-
                       collect(extrema(fitted_y))) < 1e-4
end

@testset "crossing_panels counts panels from 1" begin
    @test isnothing(crossing_panels([1.0, 0.5, 0.0, 0.5], [0.0, 0.1, 0.0, -0.1]))
    # the panel that closes the contour is the last one
    @test crossing_panels([0.0, 1.0, 1.0, 2.0], [0.0, 2.0, -2.0, 1.0]) == (2, 4)
end

@testset "the airfoil helpers give first and second derivatives" begin
    x_contour, y_contour = kulfan_to_coordinates(
        KulfanParameters(fill(0.15, 8), fill(-0.05, 8), 0.0, 0.0))
    basis = KulfanBasis()
    function turned(x)
        x_turned, y_turned = x[1] .* x_contour, x[1] .* y_contour
        turn_trailing_edge!(x[2] / 10, x_turned, y_turned, -0.01x[1], 0.05x[1], 0.7x[1];
            thickness_frac=1.0)
        return [x_turned; y_turned]
    end
    helpers = (
        ("flat_plate_cf", x -> [VortexStepMethod.AirfoilAero.flat_plate_cf(x[1], 1e6x[2])], [0.3, 1.0]),
        ("get_lower_upper",
            x -> collect(get_lower_upper(x_contour, y_contour .* x[1], x[2])), [1.0, 0.7]),
        ("turn_trailing_edge!", turned, [1.0, 1.0]),
        ("contour_shape_matrix", x -> vec(contour_shape_matrix(x, 8)), [0.2, 0.5]),
        ("chord_line", x -> collect(chord_line(basis, basis.x .* x[1])), [1.0]),
        ("control_point_deflection",
            x -> control_point_deflection(basis, [0.2, 0.7], x), [0.01, 0.02]),
    )
    central(f, x; step=1e-5) = reduce(hcat, [(f(x .+ step .* (eachindex(x) .== i)) .-
        f(x .- step .* (eachindex(x) .== i))) ./ 2step for i in eachindex(x)])
    @testset "$name" for (name, helper, x) in helpers
        jacobian(y) = vec(ForwardDiff.jacobian(helper, y))
        @test norm(jacobian(x)) > 1e-4
        @test jacobian(x) ≈ vec(central(helper, x)) rtol = 1e-7
        @test ForwardDiff.jacobian(jacobian, x) ≈ central(jacobian, x) rtol = 1e-7 atol = 1e-9
    end
end
