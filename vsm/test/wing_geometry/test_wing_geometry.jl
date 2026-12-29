using Test
using LinearAlgebra
using VortexStepMethod
using VortexStepMethod: Wing, Section, add_section!, refine!

@testset "Wing Geometry Tests" begin
    @testset "Section default constructor" begin
        s = Section()
        @test s isa Section{Float64}
        @test s.LE_point == zeros(3)
        @test s.TE_point == zeros(3)
        @test s.aero_model === INVISCID
        @test isnothing(s.aero_data)
    end

    @testset "Wing initialization" begin
        example_wing = Wing(10; spanwise_distribution=LINEAR)
        @test example_wing.n_panels == 10
        @test example_wing.spanwise_distribution == LINEAR
        @test example_wing.spanwise_direction ≈ [0.0, 1.0, 0.0]
        @test length(example_wing.unrefined_sections) == 0
    end

    @testset "Add section" begin
        example_wing = Wing(10)
        add_section!(example_wing, [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0], INVISCID)
        @test length(example_wing.unrefined_sections) == 1
        
        section = example_wing.unrefined_sections[1]
        @test section.LE_point ≈ [0.0, 0.0, 0.0]
        @test section.TE_point ≈ [-1.0, 0.0, 0.0]
        @test section.aero_model === INVISCID
    end

    @testset "Vector polar data" begin
        wing = Wing(2; remove_nan=true)
        
        # Create vector data with NaNs
        alpha = range(-10, 10, 21)
        cl = cos.(alpha)
        cd = sin.(alpha)
        cm = zeros(21)
        
        # Insert NaNs
        cl[5] = NaN
        cd[10] = NaN
        cm[15] = NaN
        
        aero_data = (collect(alpha), cl, cd, cm)
        add_section!(wing, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], POLAR_VECTORS, aero_data)
        
        # Check if NaNs were removed consistently
        cleaned_data = wing.unrefined_sections[1].aero_data
        @test length(cleaned_data[1]) == 18  # 21 - 3 NaN positions
        @test !any(isnan, cleaned_data[2])   # cl
        @test !any(isnan, cleaned_data[3])   # cd
        @test !any(isnan, cleaned_data[4])   # cm
        @test all(diff(cleaned_data[1]) .> 0) # alpha still monotonic
    end

    @testset "Matrix polar data" begin
        wing = Wing(2)
        
        # Create matrix data with NaNs
        alpha = collect(range(-10, 10, 21))
        delta = collect(range(-5, 5, 11))
        cl = [cos(a) * cos(b) for a in alpha, b in delta]
        cd = [sin(a) * sin(b) for a in alpha, b in delta]
        cm = zeros(21, 11)
        
        # Insert NaNs at various positions
        cl[5,3] = NaN
        cd[10,5] = NaN
        cm[15,7] = NaN
        
        aero_data = (alpha, delta, cl, cd, cm)
        add_section!(wing, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], POLAR_MATRICES, aero_data)
        
        # Check if NaNs were removed consistently
        cleaned_data = wing.unrefined_sections[1].aero_data
        @test !any(isnan, cleaned_data[3])   # cl
        @test !any(isnan, cleaned_data[4])   # cd
        @test !any(isnan, cleaned_data[5])   # cm
        @test all(diff(cleaned_data[1]) .> 0) # alpha still monotonic
        @test all(diff(cleaned_data[2]) .> 0) # delta still monotonic
    end

    @testset "sections between two take their polars at their shares" begin
        alpha, delta = [-0.2, 0.0, 0.2], [-0.1, 0.1]
        cl = [1.0 2.0; 3.0 4.0; 5.0 6.0]
        tables(level) = (cl .+ level, 0.1cl .+ level, -0.1cl .- level)
        vectors(level) = map(table -> table[:, 1], tables(level))
        for (model, left, right) in (
                (POLAR_MATRICES, (alpha, delta, tables(0)...), (alpha, delta, tables(6)...)),
                (POLAR_VECTORS, (alpha, vectors(0)...), (alpha, vectors(6)...)),
                (POLY, vectors(0), vectors(6)))
            wing = Wing(4)
            add_section!(wing, [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], model, left)
            add_section!(wing, [0.0, -1.0, 0.0], [1.0, -1.0, 0.0], model, right)
            refine!(wing)
            found = wing.refined_sections[4].aero_data
            expected = map((one, other) -> 0.25one + 0.75other, left, right)
            @test all(map(≈, found, expected))
        end
    end

    @testset "sections in any order are laid as $distribution says" for
            (distribution, places) in (
                (LINEAR, [1.0, 0.5, 0.0, -0.5, -1.0]),
                (COSINE, cos.(range(0, π, 5))),
                (SPLIT_PROVIDED, [1.0, 0.75, 0.5, -0.25, -1.0]),
                (BILLOWING, [1.0, 0.75, 0.5, -0.25, -1.0]))
        wing = Wing(4; spanwise_distribution=distribution, billowing_percentage=5.0)
        for y in (-1.0, 1.0, 0.5)
            add_section!(wing, [0.0, y, 0.0], [1.0, y, 0.0], INVISCID)
        end
        refine!(wing)
        @test [section.LE_point for section in wing.refined_sections] ≈
              [[0.0, y, 0.0] for y in places]
        billows = distribution == BILLOWING
        sags = [abs(section.TE_point[3]) > 0.01 for section in wing.refined_sections]
        @test sags == [false, billows, false, billows, false]
    end

    @testset "use_prior_polar reuses refined aero data" begin
        alpha = deg2rad.([-5.0, 0.0, 5.0])
        left_aero = (collect(alpha), [1.0, 1.2, 1.4], [0.1, 0.11, 0.12], [0.01, 0.02, 0.03])
        right_aero =
            (collect(alpha), [3.0, 3.2, 3.4], [0.3, 0.31, 0.32], [0.03, 0.04, 0.05])

        wing = Wing(4; spanwise_distribution=LINEAR, use_prior_polar=true)
        add_section!(wing, [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], POLAR_VECTORS, left_aero)
        add_section!(wing, [0.0, -1.0, 0.0], [1.0, -1.0, 0.0], POLAR_VECTORS, right_aero)
        refine!(wing)

        baseline_section_aero = map(copy, wing.refined_sections[3].aero_data)
        baseline_le = copy(wing.refined_sections[1].LE_point)

        wing.unrefined_sections[1].aero_data =
            (collect(alpha), fill(99.0, 3), fill(9.0, 3), fill(0.9, 3))
        wing.unrefined_sections[2].aero_data =
            (collect(alpha), fill(-99.0, 3), fill(8.0, 3), fill(-0.8, 3))
        wing.unrefined_sections[1].LE_point .+= [0.2, 0.0, 0.0]
        wing.unrefined_sections[1].TE_point .+= [0.2, 0.0, 0.0]
        refine!(wing)

        @test wing.refined_sections[3].aero_data == baseline_section_aero
        @test !isapprox(wing.refined_sections[1].LE_point[1], baseline_le[1])

        wing_no_reuse = Wing(4; spanwise_distribution=LINEAR, use_prior_polar=false)
        add_section!(wing_no_reuse, [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], POLAR_VECTORS,
            left_aero)
        add_section!(wing_no_reuse, [0.0, -1.0, 0.0], [1.0, -1.0, 0.0], POLAR_VECTORS,
            right_aero)
        refine!(wing_no_reuse)
        no_reuse_baseline = map(copy, wing_no_reuse.refined_sections[3].aero_data)

        wing_no_reuse.unrefined_sections[1].aero_data =
            (collect(alpha), fill(99.0, 3), fill(9.0, 3), fill(0.9, 3))
        wing_no_reuse.unrefined_sections[2].aero_data =
            (collect(alpha), fill(-99.0, 3), fill(8.0, 3), fill(-0.8, 3))
        refine!(wing_no_reuse)

        @test wing_no_reuse.refined_sections[3].aero_data != no_reuse_baseline
    end

    @testset "Surface tables across a coarsening remesh" begin
        surface_table(scale) = VortexStepMethod.SectionAero(
            deg2rad.([-5.0, 0.0, 5.0]), [0.0],
            reshape(collect(range(0.0, 1.0; length=4)), 4, 1),
            fill(0.05, 4, 1), fill(scale, 4, 3, 1), fill(0.1 * scale, 4, 3, 1))

        alpha = deg2rad.([-5.0, 0.0, 5.0])
        polar = (collect(alpha), [1.0, 1.2, 1.4], [0.1, 0.11, 0.12],
                 [0.01, 0.02, 0.03])
        span_ys = [1.0, 0.5, 0.0, -0.5, -1.0]
        scales = [1.0, 2.0, 10.0, 4.0, 5.0]

        function fine_wing(; use_prior_polar, tables=true)
            wing = Wing(8; spanwise_distribution=LINEAR, use_prior_polar)
            for (y, scale) in zip(span_ys, scales)
                add_section!(wing, [0.0, y, 0.0], [1.0, y, 0.0], POLAR_VECTORS,
                             polar, tables ? surface_table(scale) : nothing)
            end
            refine!(wing)
            return wing
        end

        function keep_endpoints!(wing)
            wing.unrefined_sections = [wing.unrefined_sections[1],
                                       wing.unrefined_sections[end]]
            wing.n_unrefined_sections = Int16(2)
            refine!(wing; recompute_mapping=true, sort_sections=false)
            return wing
        end

        peak(wing) = maximum(maximum(s.section_aero.cp)
                             for s in wing.refined_sections)

        wing = fine_wing(use_prior_polar=true)
        baseline = [copy(s.section_aero.cp) for s in wing.refined_sections]
        @test peak(wing) > 5.0

        keep_endpoints!(wing)
        @test [s.section_aero.cp for s in wing.refined_sections] == baseline
        # Only the dropped mid section carries a cp above 5; blending the two
        # surviving endpoints cannot reach one.
        @test peak(wing) > 5.0

        @test peak(keep_endpoints!(fine_wing(use_prior_polar=false))) <= 5.0 + 1e-9

        bare = fine_wing(use_prior_polar=true, tables=false)
        @test all(isnothing(s.section_aero) for s in bare.refined_sections)
        for (section, scale) in zip(bare.unrefined_sections, scales)
            section.section_aero = surface_table(scale)
        end
        refine!(bare; recompute_mapping=true, sort_sections=false)
        @test all(!isnothing(s.section_aero) for s in bare.refined_sections)
        @test peak(bare) > 5.0
    end

    @testset "Refined panel mapping" begin
        # Test that refined panel mapping actually maps each panel to its closest unrefined
        # panel

        @testset "LINEAR distribution" begin
            n_panels = 20
            span = 10.0

            wing = Wing(n_panels; spanwise_distribution=LINEAR)
            # 3 sections
            add_section!(wing, [0.0, span/2, 0.0], [1.0, span/2, 0.0], INVISCID)
            add_section!(wing, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], INVISCID)
            add_section!(wing, [0.0, -span/2, 0.0], [1.0, -span/2, 0.0], INVISCID)

            refine!(wing)

            @test length(wing.refined_panel_mapping) == n_panels

            # Manually verify each refined panel is mapped to its closest unrefined section
            n_unrefined_sections = length(wing.unrefined_sections)
            for refined_panel_idx in 1:n_panels
                # Calculate refined panel center
                le_mid = (wing.refined_sections[refined_panel_idx].LE_point +
                         wing.refined_sections[refined_panel_idx+1].LE_point) / 2
                te_mid = (wing.refined_sections[refined_panel_idx].TE_point +
                         wing.refined_sections[refined_panel_idx+1].TE_point) / 2
                refined_center = (le_mid + te_mid) / 2

                # Find closest unrefined section manually
                min_dist = Inf
                closest_idx = 1
                for unrefined_section_idx in 1:n_unrefined_sections
                    le_point = wing.unrefined_sections[unrefined_section_idx].LE_point
                    te_point = wing.unrefined_sections[unrefined_section_idx].TE_point
                    unrefined_center = (le_point + te_point) / 2

                    dist = norm(refined_center - unrefined_center)
                    if dist < min_dist
                        min_dist = dist
                        closest_idx = unrefined_section_idx
                    end
                end

                # Verify mapping is correct
                @test wing.refined_panel_mapping[refined_panel_idx] == closest_idx
            end
        end

        @testset "COSINE distribution" begin
            n_panels = 30
            span = 20.0

            wing = Wing(n_panels; spanwise_distribution=COSINE)
            # 4 sections
            add_section!(wing, [0.0, span/2, 0.0], [1.0, span/2, 0.0], INVISCID)
            add_section!(wing, [0.0, span/6, 0.0], [1.0, span/6, 0.0], INVISCID)
            add_section!(wing, [0.0, -span/6, 0.0], [1.0, -span/6, 0.0], INVISCID)
            add_section!(wing, [0.0, -span/2, 0.0], [1.0, -span/2, 0.0], INVISCID)

            refine!(wing)

            @test length(wing.refined_panel_mapping) == n_panels

            # Verify each panel is mapped to its closest unrefined section
            n_unrefined_sections = length(wing.unrefined_sections)
            for refined_panel_idx in 1:n_panels
                # Calculate refined panel center
                le_mid = (wing.refined_sections[refined_panel_idx].LE_point +
                         wing.refined_sections[refined_panel_idx+1].LE_point) / 2
                te_mid = (wing.refined_sections[refined_panel_idx].TE_point +
                         wing.refined_sections[refined_panel_idx+1].TE_point) / 2
                refined_center = (le_mid + te_mid) / 2

                # Find closest unrefined section manually
                min_dist = Inf
                closest_idx = 1
                for unrefined_section_idx in 1:n_unrefined_sections
                    le_point = wing.unrefined_sections[unrefined_section_idx].LE_point
                    te_point = wing.unrefined_sections[unrefined_section_idx].TE_point
                    unrefined_center = (le_point + te_point) / 2

                    dist = norm(refined_center - unrefined_center)
                    if dist < min_dist
                        min_dist = dist
                        closest_idx = unrefined_section_idx
                    end
                end

                # Verify mapping is correct
                @test wing.refined_panel_mapping[refined_panel_idx] == closest_idx
            end
        end

        @testset "SPLIT_PROVIDED distribution" begin
            n_panels = 12

            wing = Wing(n_panels; spanwise_distribution=SPLIT_PROVIDED)
            # 4 sections
            add_section!(wing, [0.0, 6.0, 0.0], [1.0, 6.0, 0.0], INVISCID)
            add_section!(wing, [0.0, 2.0, 0.0], [1.0, 2.0, 0.0], INVISCID)
            add_section!(wing, [0.0, -2.0, 0.0], [1.0, -2.0, 0.0], INVISCID)
            add_section!(wing, [0.0, -6.0, 0.0], [1.0, -6.0, 0.0], INVISCID)

            refine!(wing)

            @test length(wing.refined_panel_mapping) == n_panels

            # Verify each panel is mapped to its closest unrefined section
            n_unrefined_sections = length(wing.unrefined_sections)
            for refined_panel_idx in 1:n_panels
                # Calculate refined panel center
                le_mid = (wing.refined_sections[refined_panel_idx].LE_point +
                         wing.refined_sections[refined_panel_idx+1].LE_point) / 2
                te_mid = (wing.refined_sections[refined_panel_idx].TE_point +
                         wing.refined_sections[refined_panel_idx+1].TE_point) / 2
                refined_center = (le_mid + te_mid) / 2

                # Find closest unrefined section manually
                min_dist = Inf
                closest_idx = 1
                for unrefined_section_idx in 1:n_unrefined_sections
                    le_point = wing.unrefined_sections[unrefined_section_idx].LE_point
                    te_point = wing.unrefined_sections[unrefined_section_idx].TE_point
                    unrefined_center = (le_point + te_point) / 2

                    dist = norm(refined_center - unrefined_center)
                    if dist < min_dist
                        min_dist = dist
                        closest_idx = unrefined_section_idx
                    end
                end

                # Verify mapping is correct
                @test wing.refined_panel_mapping[refined_panel_idx] == closest_idx
            end
        end


        @testset "a panel midway between two sections maps outboard" begin
            wing = Wing(10; spanwise_distribution=LINEAR)
            add_section!(wing, [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], INVISCID)
            add_section!(wing, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], INVISCID)
            add_section!(wing, [0.0, -1.0, 0.0], [1.0, -1.0, 0.0], INVISCID)
            refine!(wing)
            # panels 3 and 8 are centred at y = ±0.5, midway between two sections
            @test wing.refined_panel_mapping == Int16[1, 1, 1, 2, 2, 2, 2, 3, 3, 3]
        end
    end

    @testset "UNCHANGED preserves sections exactly" begin
        n_panels = 4
        span = 10.0
        wing = Wing(n_panels; spanwise_distribution=UNCHANGED)
        ys = range(span/2, -span/2; length=n_panels+1)
        for y in ys
            add_section!(wing,
                [0.0, y, 0.0], [-1.0, y, 0.0], INVISCID)
        end
        refine!(wing)
        @test length(wing.refined_sections) == n_panels + 1
        for (i, sec) in enumerate(wing.refined_sections)
            @test isapprox(sec.LE_point,
                wing.unrefined_sections[i].LE_point;
                atol=1e-14)
            @test isapprox(sec.TE_point,
                wing.unrefined_sections[i].TE_point;
                atol=1e-14)
            chord = norm(sec.TE_point - sec.LE_point)
            @test isapprox(chord, 1.0; atol=1e-14)
        end
        # Re-refine preserves same result
        refine!(wing)
        for (i, sec) in enumerate(wing.refined_sections)
            @test isapprox(sec.LE_point,
                wing.unrefined_sections[i].LE_point;
                atol=1e-14)
        end
    end
end
