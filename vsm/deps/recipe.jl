# What the BinaryBuilder recipes of both libraries share: `build_tarballs.jl` here and in
# the package above. Run through `bin/build_libraries`.
using BinaryBuilder, Pkg, TOML

"What the compiled solver is made from, in the folder of its package."
const SOLVER_SOURCES = readlines(joinpath(@__DIR__, "sources.txt"))
# as CMakeLists.txt names it
const LEADINGFOIL_COMMIT = "3ee5b95efc903d704c3ed7ca90b960622db73b3e"
const LEADINGFOIL = ArchiveSource(
    "https://github.com/OpenSourceAWE/LeadingFoil.jl/archive/$LEADINGFOIL_COMMIT.tar.gz",
    "1d8687888090806c5d37affb66a5ef4998b9a3ff695edba7c3a9a6af6abc0783")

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
    build_library(arguments, name, root, sources; component, licences, options="")

Build the CMake target `name` of the `sources` and LeadingFoil with GCC, install its `component` with the
`licences`, and make the package `<name>_jll` of it, with the version of the package in
`root`; one deployed `local` goes to the folder `jll` there. The kernels' code is generated
by programs for the computer that builds, then compiled for the one the library is for.
"""
function build_library(arguments, name, root, sources; component, licences, options="")
    version = VersionNumber(TOML.parsefile(joinpath(root, "Project.toml"))["version"])
    options *= " -DFETCHCONTENT_SOURCE_DIR_LEADINGFOIL=" *
               "\$WORKSPACE/srcdir/LeadingFoil.jl-$LEADINGFOIL_COMMIT"
    script = """
    cd \$WORKSPACE/srcdir
    case \$target in
        x86_64-*) arch=x86-64-v3 ;;
        aarch64-*) arch=armv8-a ;;
        *) echo "no processor is chosen for \$target" >&2; exit 1 ;;
    esac
    cmake=\${host_bindir}/cmake # the one of the build image is too old
    toolchain=\${CMAKE_TARGET_TOOLCHAIN%.*}_gcc.cmake
    \$cmake -S . -B host -DCMAKE_TOOLCHAIN_FILE=\${CMAKE_HOST_TOOLCHAIN} $options \\
        -DCMAKE_BUILD_TYPE=Release -DVSM_ARCH=x86-64 \\
        -Dcasadi_DIR=\${host_prefix}/lib/cmake/casadi \\
        -DEigen3_DIR=\${host_prefix}/share/eigen3/cmake
    \$cmake --build host --target kernel_sources -j \${nproc}
    mkdir kernel_sources
    find host -path '*/generated/*' -exec cp {} kernel_sources \\;
    \$cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=\$toolchain $options \\
        -DCMAKE_BUILD_TYPE=Release -DVSM_ARCH=\$arch \\
        -DVSM_KERNEL_SOURCES=\$PWD/kernel_sources -DEigen3_DIR=\${prefix}/share/eigen3/cmake
    \$cmake --build build --target $name -j \${nproc}
    \$cmake --install build --strip --component $component --prefix \${prefix}
    install_license $licences
    """
    products = [LibraryProduct("lib$name", Symbol("lib$name"))]
    eigen = PackageSpec(name="Eigen_jll", version=v"3.4.0+0")
    dependencies = [HostBuildDependency("CMake_jll"), HostBuildDependency("CasADi_jll"),
        HostBuildDependency(eigen), BuildDependency(eigen)]
    platforms = [Platform("x86_64", "linux"), Platform("aarch64", "linux"),
        Platform("x86_64", "macos"), Platform("aarch64", "macos"),
        Platform("x86_64", "windows")]
    BinaryBuilder.devdir[] = joinpath(root, "jll") # else as when BinaryBuilder was compiled
    build_tarballs(arguments, name, version, [sources; LEADINGFOIL], script, platforms,
        products, dependencies; preferred_gcc_version=v"13", lock_microarchitecture=false,
        allow_unsafe_flags=true, julia_compat="1.10")
end
