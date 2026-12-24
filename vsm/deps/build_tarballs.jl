include("recipe.jl")

const ROOT = dirname(@__DIR__)

build_library(ARGS, "vortex_step_method", v"6.3.1", ROOT, [checked_out(ROOT, SOLVER_SOURCES)];
    component="vsm_library", licences="LICENSE LICENSE-MIT NOTICE")
