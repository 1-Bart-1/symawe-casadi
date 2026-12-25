using VortexStepMethod
using VortexStepMethod: SolverError, empty_pack, make_panels, pack, packed_number,
    packed_vector, panel_axes,
    panel_chord_weight, panel_force_directions, panel_loads, dynamic_pressure,
    flow_curvature_cm, directions_of, pack_polars, section_loads, spanwise_flow_drag,
    unpack!, without_derivatives
using ForwardDiff
using LinearAlgebra
using StaticArrays
using Test

if !@isdefined(swept_wing)
    include("../utils.jl")
end

@testset "Compiled solver" begin
    @testset "numbers and their derivatives go in and out unchanged" begin
        plain = [1.0 2.0; 3.0 4.0]
        @test pack(plain) == reshape([1.0, 3.0, 2.0, 4.0], 4, 1)
        @test unpack!(similar(plain), pack(plain)) == plain
        duals = ForwardDiff.Dual{:tag}.([1.0, 2.0], [3.0, 4.0], [5.0, 6.0])
        @test pack(duals) == [1.0 3.0 5.0; 2.0 4.0 6.0]
        @test all(unpack!(similar(duals), pack(duals)) .=== duals)
        nested = ForwardDiff.Dual{:outer}.(duals, 10 .* duals)
        @test pack(nested) ==
            [1.0 3.0 5.0 10.0 30.0 50.0; 2.0 4.0 6.0 20.0 40.0 60.0]
        @test all(unpack!(similar(nested), pack(nested)) .=== nested)
        third = ForwardDiff.Dual{:third}(nested[1], nested[1])
        @test_throws ArgumentError directions_of(typeof(third))
        @test pack(eltype(duals), 7.0) == [7.0 0.0 0.0]
        @test without_derivatives("it", ForwardDiff.Dual(2.0, 0.0)) == 2.0
        @test_throws "with respect to it" without_derivatives("it",
            ForwardDiff.Dual(2.0, 1.0))
    end

    @testset "what the library refuses is an error that says why" begin
        @test_throws SolverError make_panels(Float64, zeros(3), zeros(3), 0.25, 0.75)
        @test sprint(showerror, SolverError("no wake")) == "no wake"
    end

    # SymbolicAWEModels traces the functions of panel_aerodynamics.jl symbolically
    body_aero = BodyAerodynamics([swept_wing(12)])

    @testset "panel_axes gives the library's panels" begin
        widths = [panel.width for panel in body_aero.panels]
        for (i, panel) in enumerate(body_aero.panels)
            weight = panel_chord_weight(i == 1 ? nothing : widths[i - 1], widths[i],
                i == length(widths) ? nothing : widths[i + 1])
            axes = panel_axes(SVector{3}(panel.LE_point_1), SVector{3}(panel.TE_point_1),
                SVector{3}(panel.LE_point_2), SVector{3}(panel.TE_point_2), weight)
            for name in (:x_airf, :y_airf, :z_airf, :chord, :width)
                @test getproperty(axes, name) ≈ getproperty(panel, name) atol = 1e-13
            end
        end
    end

    @testset "panel_loads gives the library's section loads" begin
        (; panels) = body_aero
        n = length(panels)
        rho, viscosity = 1.2, 1.8e-5
        alpha, speed = collect(range(-0.1, 0.3, n)), collect(range(10.0, 30.0, n))
        direction, pitch_rate = alpha .+ 0.05, collect(range(-1.0, 1.0, n))
        along_span = collect(range(-5.0, 5.0, n))
        velocity = reduce(vcat, speed[i] .* (cos(alpha[i]) .* panel.x_airf .+
            sin(alpha[i]) .* panel.z_airf) .+ along_span[i] .* panel.y_airf
            for (i, panel) in enumerate(panels))
        loads = section_loads(VortexStepMethod.pack_panels(body_aero),
            pack_polars(body_aero), pack(alpha), pack(speed), pack(direction),
            pack(Float64, rho), pack(Float64, viscosity); velocity=pack(velocity),
            pitch_rate=pack(pitch_rate))
        for (i, panel) in enumerate(panels)
            axes = panel_axes(panel)
            friction = spanwise_flow_drag(speed[i], along_span[i], panel.chord, rho,
                viscosity)
            cl = VortexStepMethod.calculate_cl(panel, alpha[i])
            cd = VortexStepMethod.calculate_cd(panel, alpha[i])
            cm = VortexStepMethod.calculate_cm(panel, alpha[i]) +
                flow_curvature_cm(pitch_rate[i], panel.chord, speed[i])
            traced = panel_loads(axes, panel_force_directions(axes, direction[i]),
                dynamic_pressure(rho, rho, speed[i]), cl, cd + friction.delta_cd, cm;
                c_span=friction.c_span)
            @test packed_vector(Float64, loads.force, i) ≈ traced.force rtol = 1e-12
            @test packed_vector(Float64, loads.moment, i) ≈
                  traced.pitching_moment .* axes.y_airf rtol = 1e-12
        end
    end

    @testset "a polar goes to the library as the panel evaluates it" begin
        coefficients(panel, alpha) = [VortexStepMethod.calculate_cl(panel, alpha),
            VortexStepMethod.calculate_cd_cm(panel, alpha)...]
        function given(body_aero, alpha)
            T = typeof(alpha)
            found = [empty_pack(T, 1) for _ in 1:3]
            VortexStepMethod.checked(@ccall VortexStepMethod.library.vsm_coefficients(
                1::Cint, directions_of(T)::VortexStepMethod.Directions,
                pack_polars(body_aero)::Ptr{VortexStepMethod.PolarPointers},
                pack(T, alpha)::Ptr{Cdouble}, found[1]::Ptr{Cdouble},
                found[2]::Ptr{Cdouble}, found[3]::Ptr{Cdouble})::Cint)
            return [packed_number(T, values, 1) for values in found]
        end
        "Value, slope and curvature of the coefficients at `alpha`."
        function expansion(coefficients_at, alpha)
            slopes(x) = ForwardDiff.derivative(coefficients_at, x)
            return [coefficients_at(alpha); slopes(alpha);
                ForwardDiff.derivative(slopes, alpha)]
        end
        poly = Wing(1)
        for y in (1.0, -1.0)
            add_section!(poly, [0.0, y, 0.0], [1.0, y, 0.0], POLY,
                ([0.1, 0.08, -1e-3], [0.02, 0.0, 3e-4], [-0.05, 1e-3]))
        end
        refine!(poly)
        body_aero = BodyAerodynamics([poly])
        panel = only(body_aero.panels)
        for alpha in deg2rad.((-170.0, -90.5, -19.96, -3.33, 0.0, 12.34, 20.01, 45.5))
            @test expansion(x -> given(body_aero, x), alpha) ≈
                expansion(x -> coefficients(panel, x), alpha) rtol = 1e-12
        end

        alphas, deltas = deg2rad.([-10.0, 0.0, 10.0]), deg2rad.([-5.0, 0.0, 5.0])
        cl = [2π * a + d for a in alphas, d in deltas]
        flapped = Wing(1; remove_nan=false)
        for y in (1.0, -1.0)
            add_section!(flapped, [0.0, y, 0.0], [1.0, y, 0.0], POLAR_MATRICES,
                (alphas, deltas, cl, 0.1cl, 0.2cl))
        end
        refine!(flapped)
        flapped.delta_dist .= deg2rad(2.0)
        polar = only(pack_polars(BodyAerodynamics([flapped])).polars)
        # not a number where the table says nothing
        @test isnan(polar.cl[1]) && isnan(polar.cl[end])
        @test polar.cl[2:4] ≈ 2π .* alphas .+ deg2rad(2.0)
        for delta in deg2rad.((-5.0, -1.0, 0.0, 4.0, 5.0))
            flapped.delta_dist .= delta
            body_aero = BodyAerodynamics([flapped])
            for alpha in deg2rad.((-10.0, -3.0, 0.0, 9.0))
                @test given(body_aero, alpha) ≈
                    coefficients(only(body_aero.panels), alpha) atol = 1e-15
            end
        end
    end
end
