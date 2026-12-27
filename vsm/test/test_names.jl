using Test, VortexStepMethod

# Scratch of 6.3.1's own solve, filaments, network and caches, which the library holds here
const FIELDS_NOT_KEPT = Dict(
    :BodyAerodynamics => [:work_vectors, :AIC_aero_center, :cache],
    :LivePolars => [:knots, :inputs, :pressure_inputs, :work, :reynolds, :alpha_at,
                    :sample_cl, :sample_cd, :sample_cm, :sample_confidence, :ue_upper,
                    :ue_lower, :arc, :pressure_scratch, :residual, :weight_delta],
    :NeuralFoilModel => [:weights, :biases, :layer_indices, :mean_inputs, :inv_cov_inputs,
                         :n_inputs],
    :Solver => [:nonlin_jac, :nonlin_residual, :nonlin_residual_perturbed,
                :nonlin_gamma_perturbed, :nonlin_ipiv, :viscosity, :cache, :cache_base,
                :cache_lin],
    :VSMSolution => [:_y_airf_dist, :_z_airf_dist, :_chord_dist],
    :Wing => [:cache])

# `backend` chose how trims were differentiated, which the library does exactly
const KEYWORDS_NOT_KEPT = Dict(:trim_angle => [:backend])

"""The package's module and those in it."""
function modules()
    inner = filter(value -> value isa Module,
                   getfield.(Ref(VortexStepMethod), names(VortexStepMethod; all=true)))
    return union([VortexStepMethod], inner)
end

"""What the package lacks of an export of 6.3.1, of the package or of a module in it, with
its keywords or fields `wanted`."""
function lacking(name, wanted)
    home = findfirst(owner -> Base.isexported(owner, name), modules())
    isnothing(home) && return ["$name is not exported"]
    value = getfield(modules()[home], name)
    own = if value isa DataType && isstructtype(value)
        union(fieldnames(value), reduce(union, Base.kwarg_decl.(methods(value)); init=[]),
              get(FIELDS_NOT_KEPT, name, []))
    elseif value isa Function
        reduce(union, Base.kwarg_decl.(methods(value));
            init=get(KEYWORDS_NOT_KEPT, name, Symbol[]))
    else
        wanted
    end
    isempty(own) && value isa Function && return String[]  # of an extension not loaded
    any(endswith("..."), string.(own)) && value isa Function && return String[]
    return ["$name has no $keyword" for keyword in setdiff(wanted, own)]
end

@testset "every export of 6.3.1 is here with its keywords and fields" begin
    rows = split.(readlines(joinpath(@__DIR__, "data", "names_6_3_1.txt")))
    @test length(rows) > 120
    problems = [problem for row in rows
                for problem in lacking(Symbol(row[1]), Symbol.(row[2:end]))]
    @test problems == String[]
    @test lacking(:solve_twice!, Symbol[]) == ["solve_twice! is not exported"]
    @test lacking(:refine!, [:sort_sections, :patience]) == ["refine! has no patience"]
    @test lacking(:SolverSettings, [:density, :speed]) == ["SolverSettings has no speed"]
    for (name, fields) in FIELDS_NOT_KEPT
        owner = modules()[findfirst(owner -> Base.isexported(owner, name), modules())]
        @test isempty(intersect(fields, fieldnames(getfield(owner, name))))
    end
end
