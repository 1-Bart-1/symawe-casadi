using Pkg.Artifacts
using Test

include("../../deps/released_library.jl")

@testset "Released library" begin
    mktempdir() do root
        mkpath(joinpath(root, "cpp", "nested"))
        write(joinpath(root, "CMakeLists.txt"), "project(example)")
        write(joinpath(root, "cpp", "nested", "solver.cpp"), "int solve();")
        write(joinpath(root, "README.md"), "not a source")
        parts = ["CMakeLists.txt", "cpp"]
        source = source_hash(root, parts)

        @testset "the hash follows the sources and nothing else" begin
            write(joinpath(root, "README.md"), "changed")
            @test source_hash(root, parts) == source
            @test source_hash(root, reverse(parts)) == source
            write(joinpath(root, "cpp", "nested", "solver.cpp"), "long solve();")
            @test source_hash(root, parts) != source
            write(joinpath(root, "cpp", "nested", "solver.cpp"), "int solve();")
            mv(joinpath(root, "cpp", "nested", "solver.cpp"),
                joinpath(root, "cpp", "solver.cpp"))
            @test source_hash(root, parts) != source
            source = source_hash(root, parts)
        end

        @testset "a release is used for the sources it was compiled from only" begin
            artifacts = joinpath(root, "Artifacts.toml")
            @test isnothing(prebuilt("example", artifacts, source))
            tree = create_artifact() do into
                write(joinpath(into, "libexample.so"), "compiled")
            end
            platform = Platform(arch(HostPlatform()), "linux"; libc="glibc", source)
            bind_artifact!(artifacts, "example", tree; platform)
            if Sys.islinux() && runs_prebuilt()
                @test readdir(prebuilt("example", artifacts, source)) == ["libexample.so"]
            end
            @test isnothing(prebuilt("example", artifacts, "0"^64))
            @test isnothing(prebuilt("another", artifacts, source))
            remove_artifact(tree)
        end
    end
end
