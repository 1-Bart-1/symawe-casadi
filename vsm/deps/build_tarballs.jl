include("recipe.jl")

build_library(ARGS, "vortex_step_method", v"6.3.1",
    [checked_out(dirname(@__DIR__), SOLVER_SOURCES)];
    target="vortex_step_method", component="vsm_library", licences="LICENSE LICENSE-MIT NOTICE")
