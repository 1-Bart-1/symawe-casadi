include("../vsm/deps/released_library.jl")
include("../deps/sources.jl")
using Pkg: PlatformEngines

const RELEASES = "https://github.com/1-Bart-1/symawe-casadi/releases/download"

function bind_archives(tag, folder)
    for (name, root, sources) in (("symawe_casadi", ".", KITE_SOURCES),
                                  ("vortex_step_method", "vsm", SOLVER_SOURCES))
        artifacts = joinpath(root, "Artifacts.toml")
        rm(artifacts; force=true)
        for file in filter(startswith(name * "-"), sort(readdir(folder)))
            archive = joinpath(folder, file)
            processor = String(split(chopprefix(file, name * "-"), '-')[1])
            platform = Platform(processor, "linux"; libc="glibc",
                source=source_hash(root, sources))
            tree = create_artifact(into -> PlatformEngines.unpack(archive, into))
            bind_artifact!(artifacts, name, tree; platform, lazy=true, force=true,
                download_info=[("$RELEASES/$tag/$file", bytes2hex(open(sha256, archive)))])
        end
    end
end

bind_archives(ARGS...)
