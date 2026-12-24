using VortexStepMethod
using VortexStepMethod: SolverError, make_panels, pack, packed_vector, panel_axes,
    panel_chord_weight, panel_force_directions, panel_loads, dynamic_pressure,
    flow_curvature_cm, polar_arrays, section_loads, spanwise_flow_drag, unpack!,
    without_derivatives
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
        nested = ForwardDiff.Dual{:outer}.(duals, duals)
        @test_throws ArgumentError pack(nested)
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
            map(polar_arrays, panels), pack(alpha), pack(speed), pack(direction), rho,
            viscosity; velocity=pack(velocity), pitch_rate=pack(pitch_rate))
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
        function at(polar, alpha)
            i = searchsortedlast(polar.alpha, alpha)
            share = (alpha - polar.alpha[i]) / (polar.alpha[i + 1] - polar.alpha[i])
            return [(1 - share) * values[i] + share * values[i + 1]
                for values in (polar.cl, polar.cd, polar.cm)]
        end
        poly = Wing(1)
        for y in (1.0, -1.0)
            add_section!(poly, [0.0, y, 0.0], [1.0, y, 0.0], POLY,
                ([0.1, 0.08, -1e-3], [0.02, 0.0, 3e-4], [-0.05, 1e-3]))
        end
        refine!(poly)
        panel = only(BodyAerodynamics([poly]).panels)
        # straight lines between points 0.1° apart, and 1° apart past stall
        for alpha in deg2rad.((-19.96, -3.33, 0.0, 12.34))
            @test at(polar_arrays(panel), alpha) ≈ coefficients(panel, alpha) atol = 1e-5
        end
        for alpha in deg2rad.((-90.5, 20.01, 45.5, 170.5))
            @test at(polar_arrays(panel), alpha) ≈ coefficients(panel, alpha) atol = 4e-4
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
        polar = polar_arrays(only(BodyAerodynamics([flapped]).panels))
        # not a number where the table says nothing
        @test isnan(polar.cl[1]) && isnan(polar.cl[end])
        @test polar.cl[2:4] ≈ 2π .* alphas .+ deg2rad(2.0)
    end
end
