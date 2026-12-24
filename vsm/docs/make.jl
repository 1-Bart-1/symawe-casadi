# julia --project=vsm/docs vsm/docs/make.jl, after Pkg.instantiate() in that project
using CairoMakie, MakieControlPlots
using Documenter, DocumenterMermaid
using VortexStepMethod
using VortexStepMethod: AirfoilAero, ObjAdapter, SurfplanAdapter

makedocs(;
    modules=[VortexStepMethod, AirfoilAero, ObjAdapter, SurfplanAdapter,
        Base.get_extension(VortexStepMethod, :VortexStepMethodMakieExt)],
    sitename="VortexStepMethod",
    format=Documenter.HTML(prettyurls=haskey(ENV, "CI"), size_threshold=800_000,
        repolink="https://github.com/1-Bart-1/symawe-casadi"),
    remotes=nothing,
    pages=[
        "Home" => "index.md",
        "How it works" => "explanation.md",
        "Switching from 6.3.1" => "switching.md",
        "CAD mesh to model" => "airfoil_pipeline.md",
        "Settings file" => "settings.md",
        "Examples" => "examples.md",
        "Reference frames" => "reference_frames.md",
        "Tips and tricks" => "tips_and_tricks.md",
        "Glossary" => "glossary.md",
        "Exported names" => "exported.md",
        "Internals" => "internals.md",
    ],
)
