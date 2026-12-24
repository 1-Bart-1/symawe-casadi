include("../vsm/deps/install_library.jl")
include("sources.jl")

install_library("symawe_casadi", joinpath(@__DIR__, "usr", "lib", "libsymawe_casadi.so"),
    dirname(@__DIR__), KITE_SOURCES)
