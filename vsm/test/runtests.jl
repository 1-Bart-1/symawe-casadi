using Logging, Test, VortexStepMethod

include("test_data_utils.jl")

const TEST_FILES = [
    "library/test_library.jl"
    "library/test_released_library.jl"
    "body_aerodynamics/test_body_aerodynamics.jl"
    "body_aerodynamics/test_results.jl"
    "body_aerodynamics/test_legs.jl"
    "test_refinement_validation.jl"
    "panel/test_panel.jl"
    "ram_geometry/test_kite_geometry.jl"
    "settings/test_settings.jl"
    "solver/test_solver.jl"
    "solver/test_flow_curvature.jl"
    "solver/test_viscous_drag_correction.jl"
    "solver/test_attached_trailed_force.jl"
    "solver/test_moment_units.jl"
    "solver/test_forwarddiff.jl"
    "solver/test_polar_vectors.jl"
    "solver/test_backend_comparison.jl"
    "solver/test_wing_directions.jl"
    "solver/test_unrefined_dist.jl"
    "solver/test_stability.jl"
    "solver/test_python_reference.jl"
    "verification/test_verification.jl"
    "wing_geometry/test_wing_geometry.jl"
    "wing_geometry/test_billowing.jl"
    "wing_geometry/test_refined_interpolation.jl"
    "yaml_geometry/test_yaml_geometry.jl"
    "airfoil_aero/test_airfoil_aero.jl"
    "airfoil_aero/test_live_polar.jl"
    "obj_adapter/test_obj_adapter.jl"
    "surfplan/test_surfplan.jl"
    "Aqua.jl"
]
# MakieControlPlots activates GLMakie, which needs a display: CI has one on Linux only
Sys.islinux() && push!(TEST_FILES, "plotting/test_plotting.jl")

"""Whether `file` is in the arguments' patterns, or no pattern is given."""
is_selected(file) = isempty(ARGS) || any(pattern -> occursin(pattern, file), ARGS)

with_logger(ConsoleLogger(stderr, Logging.Warn)) do
    @testset "VortexStepMethod" begin
        for file in filter(is_selected, TEST_FILES)
            include(file)
        end
    end
end
