using Libdl: dlext

"""Where `deps/build.jl` puts the compiled solver and the package loads it from."""
library_file() = joinpath(@__DIR__, "usr", "lib",
    (Sys.iswindows() ? "" : "lib") * "vortex_step_method." * dlext)
