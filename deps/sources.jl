include("../vsm/deps/sources.jl")

"What the compiled kite library is made from, in the folder of its package."
const KITE_SOURCES = ["CMakeLists.txt", "cmake", "cpp", "include", "kernels",
    joinpath.("vsm", SOLVER_SOURCES)...]
