"""
    QuireViPosEmbedding(embedding_size, number_patches; posit=Posit{32,2}, init=randn32)

A learned positional embedding evaluated in posit arithmetic with a quire, the quire version
of the vision transformer's `ViPosEmbedding` (from Boltz.jl). It adds a matrix `vectors` of
size `(embedding_size, number_patches)` to every sample: `y = x .+ vectors` (see
[`quire_add`](@ref)).

Every output entry is one posit addition, which rounds the exact sum once, so the forward
pass gives the same posits as `ViPosEmbedding` run in posit arithmetic. The quire is in the
gradient of `vectors`. It sums the cotangent over the batch, and each entry is accumulated
exactly and rounded once. `ViPosEmbedding` under Zygote instead rounds after every addition.

Arguments match `ViPosEmbedding`, plus `posit`.

## Arguments

  - `embedding_size`: length of each vector, the first dimension of the input
  - `number_patches`: number of vectors, the second dimension of the input (in the vision
    transformer, the patches plus the class token)

## Keyword Arguments

  - `posit`: posit type for the parameters and arithmetic. It must have a quire in
    UniversalNumbers: `Posit{8,0}`, `Posit{8,1}`, `Posit{8,2}`, `Posit{12,1}`,
    `Posit{16,1}`, `Posit{16,2}`, `Posit{19,2}`, `Posit{19,3}`, `Posit{32,2}`,
    `Posit{64,2}` or `Posit{64,3}`.
  - `init`: as for `ViPosEmbedding`. It is called as
    `init(rng, embedding_size, number_patches)` and the result is rounded to `posit`, so a
    `QuireViPosEmbedding` and a `ViPosEmbedding` set up with the same RNG start from the
    same vectors up to posit rounding.

## Input

  - `x` of size `(embedding_size, number_patches, batch...)`. As for `ViPosEmbedding`, any
    size that broadcasts against `vectors` works. Inputs of other element types are rounded
    to `posit` first.

## Returns

  - AbstractArray with element type `posit` and the size of `x .+ vectors`
  - Empty `NamedTuple()`

## Parameters

  - `vectors`: matrix of size `(embedding_size, number_patches)`

Parameters are stored as `posit`. Parameters of another element type (e.g. Float32 master
weights) are also accepted: they are rounded to `posit` on each forward pass, and their
gradients come back in their own element type.
"""
@concrete struct QuireViPosEmbedding{P<:Posit} <: AbstractLuxLayer
    embedding_size::Int
    number_patches::Int
    init
end

function Base.show(io::IO, m::QuireViPosEmbedding{P}) where {P}
    return print(io, "QuireViPosEmbedding(", m.embedding_size, ", ", m.number_patches,
        ", posit=", posit_string(P), ")")
end

function QuireViPosEmbedding(
    embedding_size::Integer, number_patches::Integer; posit::Type{<:Posit}=Posit{32,2},
    init=randn32,
)
    return QuireViPosEmbedding{posit_type(posit)}(embedding_size, number_patches, init)
end

function LuxCore.initialparameters(rng::AbstractRNG, m::QuireViPosEmbedding{P}) where {P}
    # Initialise exactly as the equivalent ViPosEmbedding would, then round to posit.
    return (; vectors=to_posit(P, m.init(rng, m.embedding_size, m.number_patches)))
end

LuxCore.parameterlength(m::QuireViPosEmbedding) = m.embedding_size * m.number_patches
LuxCore.statelength(::QuireViPosEmbedding) = 0

function (m::QuireViPosEmbedding{P})(x::AbstractArray, ps, st::NamedTuple) where {P}
    return quire_add(to_posit(P, x), to_posit(P, ps.vectors)), st
end

"""
    QuireClassTokens(dim; posit=Posit{32,2}, init=zeros32)

A learned class token evaluated in posit arithmetic with a quire, the quire version of the
vision transformer's `ClassTokens` (from Boltz.jl). It appends one copy of the vector
`token` of length `dim` to every sample, along the token dimension. An input of size
`(dim, tokens, batch)` gives an output of size `(dim, tokens + 1, batch)`, and as in
`ClassTokens` the token comes last, after the patches.

`ClassTokens` builds the copies as `token .* ones`. Multiplying by one doesn't round, so the
forward pass does no arithmetic and gives the same posits as `ClassTokens`. The quire is in
the gradient of `token`. It sums the cotangent of the copies over the batch, and each entry
is accumulated exactly and rounded once. `ClassTokens` under Zygote instead rounds after
every addition.

Arguments match `ClassTokens`, plus `posit`.

## Arguments

  - `dim`: length of the token, the first dimension of the input

## Keyword Arguments

  - `posit`: posit type for the parameters and arithmetic. It must have a quire in
    UniversalNumbers: `Posit{8,0}`, `Posit{8,1}`, `Posit{8,2}`, `Posit{12,1}`,
    `Posit{16,1}`, `Posit{16,2}`, `Posit{19,2}`, `Posit{19,3}`, `Posit{32,2}`,
    `Posit{64,2}` or `Posit{64,3}`.
  - `init`: as for `ClassTokens`. It is called as `init(rng, dim)` and the result is rounded
    to `posit`, so a `QuireClassTokens` and a `ClassTokens` set up with the same RNG start
    from the same token up to posit rounding.

## Input

  - `x` of size `(dim, tokens, batch)`. As for `ClassTokens`, the last dimension is the
    batch and the token is concatenated along the one before it. Inputs of other element
    types are rounded to `posit` first.

## Returns

  - AbstractArray with element type `posit`: `x` with the token appended to every sample
  - Empty `NamedTuple()`

## Parameters

  - `token`: vector of length `dim`

Parameters are stored as `posit`. Parameters of another element type (e.g. Float32 master
weights) are also accepted: they are rounded to `posit` on each forward pass, and their
gradients come back in their own element type.
"""
@concrete struct QuireClassTokens{P<:Posit} <: AbstractLuxLayer
    dim::Int
    init
end

function Base.show(io::IO, m::QuireClassTokens{P}) where {P}
    return print(io, "QuireClassTokens(", m.dim, ", posit=", posit_string(P), ")")
end

function QuireClassTokens(dim::Integer; posit::Type{<:Posit}=Posit{32,2}, init=zeros32)
    return QuireClassTokens{posit_type(posit)}(dim, init)
end

function LuxCore.initialparameters(rng::AbstractRNG, m::QuireClassTokens{P}) where {P}
    # Initialise exactly as the equivalent ClassTokens would, then round to posit.
    return (; token=to_posit(P, m.init(rng, m.dim)))
end

LuxCore.parameterlength(m::QuireClassTokens) = m.dim
LuxCore.statelength(::QuireClassTokens) = 0

function (m::QuireClassTokens{P})(x::AbstractArray{<:Any,N}, ps, st::NamedTuple) where {P,N}
    X = to_posit(P, x)
    token = to_posit(P, ps.token)
    # One copy of the token per sample, of size (dim, 1, ..., 1, batch): ClassTokens'
    # `reshape(token, :, 1, ..., 1) .* ones_batch_like(x)`.
    sz = ntuple(d -> d == 1 ? length(token) : d == N ? size(X, N) : 1, N)
    tokens = broadcast_to(reshape(token, :, ntuple(_ -> 1, N - 1)...), sz)
    return cat(X, tokens; dims=Val(N - 1)), st
end
