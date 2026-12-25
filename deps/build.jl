# Builds the library of this package into deps/usr with the C++ compiler found, for the
# processor SYMAWE_ARCH names in the environment, or this one.
using CMake_jll, Ninja_jll

const SOURCE = dirname(@__DIR__)

mktempdir() do build
    options = ["-G", "Ninja", "-DCMAKE_MAKE_PROGRAM=$(Ninja_jll.ninja_path)",
               "-DCMAKE_INSTALL_PREFIX=$(joinpath(@__DIR__, "usr"))",
               "-DSYMAWE_ARCH=$(get(ENV, "SYMAWE_ARCH", "native"))"]
    run(`$(cmake()) -S $SOURCE -B $build $options`)
    run(`$(cmake()) --build $build --target symawe_casadi`)
    run(`$(cmake()) --install $build --component library`)
end
