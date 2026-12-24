# Puts the compiled solver into deps/usr/lib: the library VORTEX_STEP_METHOD_LIBRARY names
# in the environment, or one built here with the C++ compiler found, for the processor
# VSM_ARCH names, or this one.
using CMake_jll, Ninja_jll

include("library_file.jl")

function build_library(target)
    source = dirname(@__DIR__)
    mktempdir() do build
        options = ["-G", "Ninja", "-DCMAKE_MAKE_PROGRAM=$(Ninja_jll.ninja_path)",
                   "-DVSM_ARCH=$(get(ENV, "VSM_ARCH", "native"))"]
        run(`$(cmake()) -S $source -B $build $options`)
        run(`$(cmake()) --build $build --target vortex_step_method`)
        cp(joinpath(build, basename(target)), target; force=true)
    end
end

mkpath(dirname(library_file()))
if haskey(ENV, "VORTEX_STEP_METHOD_LIBRARY")
    cp(ENV["VORTEX_STEP_METHOD_LIBRARY"], library_file(); force=true, follow_symlinks=true)
else
    build_library(library_file())
end
