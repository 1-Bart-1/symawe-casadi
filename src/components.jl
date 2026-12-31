# The components of a system, whose numbers are read and changed where the library holds
# them.

const KINDS = (:points, :segments, :faces, :pulleys, :tethers, :winches, :bodies, :tubes,
               :stations, :flaps)

struct FoundProperty
    numbers::Ptr{Cdouble}
    size::Cint
    count::Cint
    kind::Cint
    refusal::Ptr{UInt8}
end

"""
One component of a system: its numbers are properties, listed by `propertynames`. A single
one reads as a number, a truth or an integer; more are an array over the library's own
memory, whose elements may be assigned. Setting one that cannot be changed says why.
"""
struct Component
    system::Handle
    kind::Symbol
    index::Int
end

"""The components of a kind, by index or by name."""
struct Components <: AbstractVector{Component}
    system::Handle
    kind::Symbol
end

count_of(system, kind) =
    checked(@ccall library.symawe_count(system::Ptr{Cvoid}, kind::Cstring)::Cint)

Base.size(all::Components) = (count_of(getfield(all, :system), all.kind),)

function Base.getindex(all::Components, index::Int)
    @boundscheck checkbounds(all, index)
    return Component(all.system, all.kind, index)
end

function Base.getindex(all::Components, name::Union{AbstractString,Symbol})
    index = findfirst(==(string(name)), component_names(all.system, all.kind))
    isnothing(index) && throw(KeyError(name))
    return Component(all.system, all.kind, index)
end

"""Numbers of a system where the library holds them, or that it worked out."""
struct HeldNumbers{N} <: AbstractArray{Float64,N}
    numbers::Array{Float64,N}
    system::Handle
    version::Int
    refusal::String
end

Base.size(held::HeldNumbers) = size(held.numbers)
Base.IndexStyle(::Type{<:HeldNumbers}) = IndexLinear()

"""The numbers, refused once the system was changed as a whole, which moves them."""
function current(held::HeldNumbers)
    held.version == version(held.system) ||
        error("the system was changed as a whole since these numbers were taken from it")
    return held.numbers
end

function Base.getindex(held::HeldNumbers, index::Int)
    GC.@preserve held return current(held)[index]
end

function Base.setindex!(held::HeldNumbers, value, index::Int)
    isempty(held.refusal) || error(held.refusal)
    GC.@preserve held current(held)[index] = value
    return held
end

function find_property(component, name)
    system, kind = getfield(component, :system), getfield(component, :kind)
    found = Ref{FoundProperty}()
    checked(@ccall library.symawe_find_property(
        system::Ptr{Cvoid}, kind::Cstring, (getfield(component, :index) - 1)::Cint,
        name::Cstring, found::Ref{FoundProperty})::Cint)
    refusal = found[].refusal == C_NULL ? "" : unsafe_string(found[].refusal)
    return found[], refusal
end

function Base.getproperty(component::Component, name::Symbol)
    system, kind = getfield(component, :system), getfield(component, :kind)
    if name === :name && kind !== :environment
        return component_names(system, kind)[getfield(component, :index)]
    end
    GC.@preserve system begin
        found, refusal = find_property(component, name)
        if found.size == found.count == 1
            number = unsafe_load(found.numbers)
            return found.kind == 0 ? number : found.kind == 1 ? number != 0 : Int(number)
        end
        shape = found.count == 1 ? (Int(found.size),) :
                found.size == 1 ? (Int(found.count),) : (Int(found.size), Int(found.count))
        numbers = unsafe_wrap(Array, found.numbers, shape)
        isempty(refusal) || (numbers = copy(numbers))
        return HeldNumbers(numbers, system, version(system), refusal)
    end
end

function Base.setproperty!(component::Component, name::Symbol, value)
    system = getfield(component, :system)
    GC.@preserve system begin
        found, refusal = find_property(component, name)
        isempty(refusal) || error(refusal)
        count = found.size * found.count
        length(value) == count ||
            throw(DimensionMismatch("$name takes $count numbers, not $(length(value))"))
        unsafe_wrap(Array, found.numbers, count) .= value isa Number ? value : vec(value)
    end
    return value
end

"""
    property_names(kind)

The names of the numbers that a kind of component has: `:environment`, `:wing` or a list of
a [`System`](@ref) by its name.
"""
function property_names(kind)
    count = checked(@ccall library.symawe_n_properties(kind::Cstring)::Cint)
    name(k) = @ccall library.symawe_property_name(kind::Cstring, k::Cint)::Ptr{UInt8}
    return [Symbol(taken(name(k))) for k in 0:count-1]
end

function Base.propertynames(component::Component)
    system, kind = getfield(component, :system), getfield(component, :kind)
    index = getfield(component, :index) - 1
    count = checked(@ccall library.symawe_n_own_properties(
        system::Ptr{Cvoid}, kind::Cstring, index::Cint)::Cint)
    own(k) = @ccall library.symawe_own_property_name(
        system::Ptr{Cvoid}, kind::Cstring, index::Cint, k::Cint)::Ptr{UInt8}
    return (:name, property_names(kind)..., (Symbol(taken(own(k))) for k in 0:count-1)...)
end

Base.show(io::IO, component::Component) =
    print(io, "component ", getfield(component, :index), " of the ",
          getfield(component, :kind))

"""The components of a `system`, or a field of the object itself."""
function component_property(system, name)
    name in KINDS && return Components(system, name)
    name === :environment && return Component(system, name, 1)
    name === :wings && return Components(system, :wing)
    name === :wing &&
        return count_of(system, name) == 0 ? nothing : Component(system, name, 1)
    return getfield(system, name)
end

"""The system of a model, whose numbers are the model's own."""
struct ModelSystem{M} <: Handle
    model::M
end

version(::ModelSystem) = 0
Base.getproperty(system::ModelSystem, name::Symbol) = component_property(system, name)
Base.propertynames(::ModelSystem) = (KINDS..., :environment, :wings, :wing)
