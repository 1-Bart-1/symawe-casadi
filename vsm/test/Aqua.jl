using Aqua, VortexStepMethod, Test
@testset "Aqua.jl" begin
    Aqua.test_all(
      VortexStepMethod;
      stale_deps=(ignore=[:FiniteDiff],),
      persistent_tasks=false
    )
end
