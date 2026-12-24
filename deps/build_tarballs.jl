include("../vsm/deps/recipe.jl")

const KITE_SOURCES = ["CMakeLists.txt", "cmake", "cpp", "include", "kernels", "schema",
    "LICENSE", "NOTICE", joinpath.("vsm", SOLVER_SOURCES)...]
# as cmake/dependencies.cmake names it
const RAPIDYAML = ArchiveSource(
    "https://github.com/biojppm/rapidyaml/releases/download/v0.10.0/rapidyaml-0.10.0-src.tgz",
    "54eb1050789809a26c780f80857b7668a5b3123405d6514a65d733e4292c690b")

const ROOT = dirname(@__DIR__)

build_library(ARGS, "symawe_casadi", ROOT, [checked_out(ROOT, KITE_SOURCES), RAPIDYAML];
    component="library", licences="LICENSE NOTICE vsm/LICENSE-MIT",
    options="-DFETCHCONTENT_SOURCE_DIR_RYML=\$WORKSPACE/srcdir/rapidyaml-0.10.0-src")
