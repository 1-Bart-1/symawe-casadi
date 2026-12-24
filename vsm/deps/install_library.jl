using CMake_jll, Ninja_jll

include("released_library.jl")

"""
    build_library(name, target, root)

Compile the CMake target `name` of the folder `root` to the file `target` with the C++
compiler found, for the processor VSM_ARCH names in the environment, or this one.
"""
function build_library(name, target, root)
    mktempdir() do build
        options = ["-G", "Ninja", "-DCMAKE_MAKE_PROGRAM=$(Ninja_jll.ninja_path)",
                   "-DVSM_ARCH=$(get(ENV, "VSM_ARCH", "native"))"]
        run(`$(cmake()) -S $root -B $build $options`)
        run(`$(cmake()) --build $build --target $name`)
        cp(joinpath(build, basename(target)), target; force=true)
    end
end

"""
    install_library(name, target, root, sources)

Put the library `name`, made from the `sources` in the folder `root`, at the path `target`:
the file <NAME>_LIBRARY names in the environment; else the one released for these sources;
else, or where VSM_ARCH names a processor, one compiled here.
"""
function install_library(name, target, root, sources)
    mkpath(dirname(target))
    library = get(ENV, uppercase(name) * "_LIBRARY", nothing)
    if isnothing(library) && !haskey(ENV, "VSM_ARCH")
        artifacts = joinpath(root, "Artifacts.toml")
        folder = prebuilt(name, artifacts, source_hash(root, sources))
        isnothing(folder) || (library = joinpath(folder, "lib", basename(target)))
    end
    isnothing(library) && return build_library(name, target, root)
    cp(library, target; force=true, follow_symlinks=true)
end
