"""
    QuireDense(in_dims => out_dims, activation=identity; posit=Posit{32,2},
               init_weight=nothing, init_bias=nothing, use_bias=True())

A fully connected layer evaluated in posit arithmetic with a quire. The forward pass is
`y = activation.(weight * x .+ bias)`, where every entry of `weight * x .+ bias` is
accumulated exactly in a quire and rounded to `posit` once (see [`quire_matmul`](@ref)).
The activation is then applied elementwise in posit arithmetic.

Arguments and keywords match Lux's `Dense`, plus `posit`.

## Arguments

  - `in_dims`: number of input dimensions
  - `out_dims`: number of output dimensions
  - `activation`: activation function

## Keyword Arguments

  - `posit`: posit type for the parameters and arithmetic. It must have a quire in
    UniversalNumbers: `Posit{8,0}`, `Posit{8,1}`, `Posit{8,2}`, `Posit{12,1}`,
    `Posit{16,1}`, `Posit{16,2}`, `Posit{19,2}`, `Posit{19,3}`, `Posit{32,2}`,
    `Posit{64,2}` or `Posit{64,3}`.
  - `init_weight`, `init_bias`, `use_bias`: as for `Dense`. Initialisation runs exactly as
    it does for `Dense` and the result is rounded to `posit`, so a `QuireDense` and a
    `Dense` set up with the same RNG start from the same weights up to posit rounding.

## Input

  - `x` must be an AbstractArray with `size(x, 1) == in_dims`. Inputs of other element
    types are rounded to `posit` first.

## Returns

  - AbstractArray with element type `posit` and dimensions `(out_dims, ...)`, where `...`
    are the dimensions of `x`
  - Empty `NamedTuple()`

## Parameters

  - `weight`: Weight Matrix of size `(out_dims, in_dims)`
  - `bias`: Bias of size `(out_dims,)` (present if `use_bias=true`)

Parameters are stored as `posit`. Parameters of another element type (e.g. Float32 master
weights) are also accepted: they are rounded to `posit` on each forward pass, and their
gradients come back in their own element type.
"""
@concrete struct QuireDense{P<:Posit} <: AbstractLuxLayer
    activation
    in_dims <: Integer
    out_dims <: Integer
    init_weight
    init_bias
    use_bias <: StaticBool
end

has_bias(d::QuireDense) = dynamic(d.use_bias)

function Base.show(io::IO, d::QuireDense{P}) where {P}
    print(io, "QuireDense($(d.in_dims) => $(d.out_dims)")
    (d.activation == identity) || print(io, ", $(d.activation)")
    has_bias(d) || print(io, ", use_bias=false")
    print(io, ", posit=", posit_string(P))
    return print(io, ")")
end

function QuireDense(mapping::Pair{<:Integer,<:Integer}, activation=identity; kwargs...)
    return QuireDense(first(mapping), last(mapping), activation; kwargs...)
end

function QuireDense(
    in_dims::Integer,
    out_dims::Integer,
    activation=identity;
    posit::Type{<:Posit}=Posit{32,2},
    init_weight=nothing,
    init_bias=nothing,
    use_bias::Union{Bool,StaticBool}=True(),
)
    return QuireDense{posit_type(posit)}(
        activation, in_dims, out_dims, init_weight, init_bias, static(use_bias)
    )
end

function LuxCore.initialparameters(rng::AbstractRNG, d::QuireDense{P}) where {P}
    # Initialise exactly as the equivalent Dense would, then round to posit.
    dense = Dense(d.in_dims => d.out_dims, d.activation; d.init_weight, d.init_bias, d.use_bias)
    return map(x -> to_posit(P, x), LuxCore.initialparameters(rng, dense))
end

LuxCore.parameterlength(d::QuireDense) = d.out_dims * d.in_dims + has_bias(d) * d.out_dims
LuxCore.statelength(::QuireDense) = 0

function LuxCore.outputsize(d::QuireDense, x::AbstractArray, ::AbstractRNG)
    return (d.out_dims, size(x)[2:(end - 1)]...)
end

function (d::QuireDense{P})(x::AbstractArray, ps, st::NamedTuple) where {P}
    weight = to_posit(P, ps.weight)
    bias = has_bias(d) ? to_posit(P, ps.bias) : nothing
    X = to_posit(P, reshape(x, size(x, 1), :))
    Z = quire_matmul(weight, X, bias)
    σ = NNlib.fast_act(d.activation, Z)
    Y = σ === identity ? Z : σ.(Z)
    return reshape(Y, :, size(x)[2:end]...), st
end
