using Test
using Logging
using VortexStepMethod
using VortexStepMethod: Wing, add_section!, refine!

@testset "Billowing" begin
    @testset "Fast path: n_panels == n_provided warns" begin
        # When n_panels equals n_provided panels, every refined section
        # is a rib — no intermediate sections to billow. Should warn.
        n_ribs_fast = 5
        n_panels_fast = n_ribs_fast - 1
        wing = Wing(n_panels_fast;
            spanwise_distribution=BILLOWING,
            billowing_percentage=10.0)
        span = 10.0
        for i in 1:n_ribs_fast
            y = span * (i - 1) / (n_ribs_fast - 1)
            add_section!(wing,
                [0.0, y, 0.0],
                [-1.0, y, 0.0],
                INVISCID)
        end
        @test_logs (:warn, r"no intermediate sections") min_level=Logging.Warn refine!(wing)

        # All refined sections should match unrefined exactly
        for (ref, unref) in zip(
                wing.refined_sections, wing.unrefined_sections)
            @test isapprox(ref.LE_point, unref.LE_point; atol=1e-8)
            @test isapprox(ref.TE_point, unref.TE_point; atol=1e-8)
        end
    end
end
