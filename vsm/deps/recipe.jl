# What the BinaryBuilder recipes of both libraries share: `build_tarballs.jl` here and in
# the package above. Run through `bin/build_libraries`.
using BinaryBuilder

"What the compiled solver is made from, in the folder of its package."
const SOLVER_SOURCES = ["CMakeLists.txt", "cmake", "cpp", "engine", "include", "kernels",
    "data/neuralfoil", "LICENSE", "LICENSE-MIT", "NOTICE"]

"""
    checked_out(root, parts) -> DirectorySource

The files that git tracks in the `parts` of the checkout `root`, as they are now.
"""
function checked_out(root, parts)
    folder = mktempdir()
    for file in readlines(`git -C $root ls-files -- $parts`)
        mkpath(dirname(joinpath(folder, file)))
        cp(joinpath(root, file), joinpath(folder, file))
    end
    return DirectorySource(folder)
end

"""
    build_library(arguments, name, version, sources; target, component, licences, options="")

Build the CMake `target` of the `sources`, install its `component` as the library `name`
with the `licences`, and make the package `<name>_jll` of it. The kernels' code is generated
by programs for the computer that builds, then compiled for the one the library is for.
"""
function build_library(arguments, name, version, sources; target, component, licences,
        options="")
    script = """
    cd \$WORKSPACE/srcdir
    case \$target in
        x86_64-*) arch=x86-64-v3 ;;
        aarch64-*) arch=armv8-a ;;
        *) echo "no processor is chosen for \$target" >&2; exit 1 ;;
    esac
    cmake -S . -B host -DCMAKE_TOOLCHAIN_FILE=\${CMAKE_HOST_TOOLCHAIN} $options \\
        -DCMAKE_BUILD_TYPE=Release -DVSM_ARCH=x86-64
    cmake --build host --target kernel_sources -j \${nproc}
    mkdir kernel_sources
    find host -path '*/generated/*' -exec cp {} kernel_sources \\;
    cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=\${CMAKE_TARGET_TOOLCHAIN} $options \\
        -DCMAKE_BUILD_TYPE=Release -DVSM_ARCH=\$arch \\
        -DVSM_KERNEL_SOURCES=\$PWD/kernel_sources
    cmake --build build --target $target -j \${nproc}
    cmake --install build --component $component --prefix \${prefix}
    install_license $licences
    """
    products = [LibraryProduct("lib$name", Symbol("lib$name"))]
    dependencies = [HostBuildDependency("CasADi_jll"), HostBuildDependency("Eigen_jll"),
        BuildDependency("Eigen_jll")]
    platforms = [Platform("x86_64", "linux"), Platform("aarch64", "linux")]
    build_tarballs(arguments, name, version, sources, script, platforms, products,
        dependencies; preferred_gcc_version=v"13", lock_microarchitecture=false,
        julia_compat="1.10")
end
