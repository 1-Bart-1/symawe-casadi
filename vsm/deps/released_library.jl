# Finds the libraries `bin/build_libraries` made for a release through an `Artifacts.toml`.
# Each entry there carries a `source` tag, the hash of the sources it was compiled from, so
# a checkout with other sources never gets one.
using Pkg.Artifacts, SHA
using Base.BinaryPlatforms: CPUID, HostPlatform, Platform, arch

"""
    source_hash(root, parts)

A hash of the names and contents of all files in the `parts`, folders or files, of `root`.
"""
function source_hash(root, parts)
    files = String[]
    for part in parts
        path = joinpath(root, part)
        isdir(path) || (push!(files, path); continue)
        for (folder, _, names) in walkdir(path)
            append!(files, joinpath.(folder, names))
        end
    end
    names = sort!(replace.(relpath.(files, root), '\\' => '/'))
    lines = [name * " " * bytes2hex(open(sha256, joinpath(root, name))) for name in names]
    return bytes2hex(sha256(join(lines, "\n")))
end

"Whether this processor runs what is compiled for x86-64-v3, or is no x86-64."
runs_prebuilt() = arch(HostPlatform()) != "x86_64" ||
    all(CPUID.test_cpu_feature, (CPUID.JL_X86_avx2, CPUID.JL_X86_fma, CPUID.JL_X86_bmi2))

"""
    prebuilt(name, artifacts, source) -> path or nothing

The folder with the library `name` compiled from the `source`, a [`source_hash`](@ref), for
this computer, downloaded where the file `artifacts` lists one.
"""
function prebuilt(name, artifacts, source)
    isfile(artifacts) && runs_prebuilt() || return nothing
    platform = HostPlatform()
    platform["source"] = source
    isnothing(artifact_meta(name, artifacts; platform)) && return nothing
    return ensure_artifact_installed(name, artifacts; platform)
end
