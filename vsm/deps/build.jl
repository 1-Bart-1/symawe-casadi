include("install_library.jl")
include("library_file.jl")
include("sources.jl")

install_library("vortex_step_method", library_file(), dirname(@__DIR__), SOLVER_SOURCES)
