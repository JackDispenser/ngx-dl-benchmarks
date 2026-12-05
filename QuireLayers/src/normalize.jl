"""
    QuireBatchNorm(chs::Integer, activation=identity; posit=Posit{32,2}, init_bias=zeros32,
                   init_scale=ones32, affine=True(), track_stats=True(), epsilon=1f-5,
                   momentum=0.1f0)

A batch normalization layer evaluated in posit arithmetic with a quire. Every channel is
normalised as

    y = activation.(scale .* (x .- μ) ./ sqrt.(σ² .+ epsilon) .+ bias)

where `μ` and `σ²` are the mean and variance of the channel over the batch in training mode,
and the running statistics tracked during training in test mode (`Lux.testmode`).

Every sum (the mean, the variance, and every entry of `scale .* (x .- μ) ./ sqrt.(σ² .+
epsilon) .+ bias`) is accumulated exactly in a quire and rounded once. Divisions by the
number of entries `n` are multiplications by the posit `1 / posit(n)`. For the mean this
multiplication happens inside the quire, before the rounding. For the variance it happens
after the rounding, since the quire only holds products of two posits. The per-channel steps
in between (`σ² + epsilon`, the square root and the division) are posit operations, as is
the activation. See [`quire_batchnorm`](@ref) for the details and the gradients.

Arguments, keywords, parameters and states match Lux's `BatchNorm`, plus `posit`. Lux's
internal `use_decomposed_implementation` keyword has no counterpart.

## Arguments

  - `chs`: size of the channel dimension, the second to last dimension of the input: the
    features of a `(features, batch)` matrix, or the channels of `(spatial..., channels,
    batch)` data such as WHCN images
  - `activation`: activation function

## Keyword Arguments

  - `posit`: posit type for the parameters, states and arithmetic. It must have a quire in
    UniversalNumbers: `Posit{8,0}`, `Posit{8,1}`, `Posit{8,2}`, `Posit{12,1}`,
    `Posit{16,1}`, `Posit{16,2}`, `Posit{19,2}`, `Posit{19,3}`, `Posit{32,2}`,
    `Posit{64,2}` or `Posit{64,3}`.
  - `epsilon`, `momentum`: as for `BatchNorm`. They are rounded to `posit` when the layer
    runs, so in 8-bit posits `epsilon=1f-5` becomes `2^-16` (`Posit{8,2}`) or `1/64`
    (`Posit{8,0}`).
  - `affine`, `init_bias`, `init_scale`: as for `BatchNorm`. Initialisation runs exactly as
    it does for `BatchNorm` and the result is rounded to `posit`.
  - `track_stats`: as for `BatchNorm`. If true, the running mean and variance are updated in
    every training step and used in test mode. If false, test mode normalises with the
    statistics of the batch, like training mode.

## Input

  - `x` with `ndims(x) >= 2` and `size(x, ndims(x) - 1) == chs`. Inputs of other element
    types are rounded to `posit` first. In training mode the batch size `size(x, ndims(x))`
    must be larger than 1, as for `BatchNorm`.

## Returns

  - AbstractArray with element type `posit` and the size of `x`
  - The state, with updated running statistics after a training step with `track_stats`

## Parameters

  - `affine=true`: `scale` and `bias`, each of shape `(chs,)`
  - `affine=false`: empty `NamedTuple()`

Parameters are stored as `posit`. Parameters of another element type (e.g. Float32 master
weights) are also accepted: they are rounded to `posit` on each forward pass, and their
gradients come back in their own element type.

## States

  - `running_mean` and `running_var`, each of shape `(chs,)` and element type `posit`
    (present if `track_stats=true`)
  - `training`: `Val(true)` in training mode, `Val(false)` in test mode
"""
@concrete struct QuireBatchNorm{P<:Posit} <: AbstractLuxLayer
    activation
    epsilon <: Real
    momentum <: Real
    chs <: Integer
    init_bias
    init_scale
    affine <: StaticBool
    track_stats <: StaticBool
end

has_affine(l::QuireBatchNorm) = dynamic(l.affine)
has_track_stats(l::QuireBatchNorm) = dynamic(l.track_stats)

function Base.show(io::IO, l::QuireBatchNorm{P}) where {P}
    print(io, "QuireBatchNorm($(l.chs)")
    (l.activation == identity) || print(io, ", $(l.activation)")
    print(io, ", affine=$(has_affine(l))")
    print(io, ", track_stats=$(has_track_stats(l))")
    print(io, ", posit=", posit_string(P))
    return print(io, ")")
end

function QuireBatchNorm(
    chs::Integer,
    activation=identity;
    posit::Type{<:Posit}=Posit{32,2},
    init_bias=zeros32,
    init_scale=ones32,
    affine::Union{Bool,StaticBool}=True(),
    track_stats::Union{Bool,StaticBool}=True(),
    epsilon=1.0f-5,
    momentum=0.1f0,
)
    return QuireBatchNorm{posit_type(posit)}(
        activation, epsilon, momentum, chs, init_bias, init_scale, static(affine),
        static(track_stats),
    )
end

# The equivalent Lux BatchNorm.
function lux_batchnorm(l::QuireBatchNorm)
    return BatchNorm(l.chs, l.activation;
        l.init_bias, l.init_scale, l.affine, l.track_stats, l.epsilon, l.momentum)
end

# Initialise exactly as the equivalent BatchNorm would, then round arrays to posit.
round_arrays(P, nt::NamedTuple) = map(v -> v isa AbstractArray ? to_posit(P, v) : v, nt)

function LuxCore.initialparameters(rng::AbstractRNG, l::QuireBatchNorm{P}) where {P}
    return round_arrays(P, LuxCore.initialparameters(rng, lux_batchnorm(l)))
end

function LuxCore.initialstates(rng::AbstractRNG, l::QuireBatchNorm{P}) where {P}
    return round_arrays(P, LuxCore.initialstates(rng, lux_batchnorm(l)))
end

LuxCore.parameterlength(l::QuireBatchNorm) = has_affine(l) * 2 * l.chs
LuxCore.statelength(l::QuireBatchNorm) = has_track_stats(l) * 2 * l.chs + 1

LuxCore.outputsize(::QuireBatchNorm, x::AbstractArray, ::AbstractRNG) = size(x)[1:(end - 1)]

# The running statistics from the state, as posits, or `nothing` without `track_stats`.
function running_statistics(l::QuireBatchNorm{P}, st::NamedTuple) where {P}
    has_track_stats(l) || return nothing, nothing
    return to_posit(P, st.running_mean), to_posit(P, st.running_var)
end

function update_state(l::QuireBatchNorm, st::NamedTuple, stats::NamedTuple)
    return has_track_stats(l) ? merge(st, stats) : st
end

ChainRulesCore.@non_differentiable running_statistics(::Any...)
ChainRulesCore.@non_differentiable update_state(::Any...)

function check_input(l::QuireBatchNorm, x::AbstractArray, st::NamedTuple)
    N = ndims(x)
    N >= 2 && size(x, N - 1) == l.chs ||
        throw(DimensionMismatch("$l needs an input with $(l.chs) channels in its second to last dimension, got one of size $(size(x))"))
    st.training isa Val{true} && size(x, N) == 1 &&
        throw(ArgumentError("Batch size for QuireBatchNorm cannot be 1 during training"))
    return nothing
end

ChainRulesCore.@non_differentiable check_input(::Any...)

function (l::QuireBatchNorm{P})(x::AbstractArray, ps, st::NamedTuple) where {P}
    check_input(l, x, st)
    X = to_posit(P, x)
    scale = has_affine(l) ? to_posit(P, ps.scale) : nothing
    bias = has_affine(l) ? to_posit(P, ps.bias) : nothing
    running_mean, running_var = running_statistics(l, st)
    Z, stats = quire_batchnorm(
        X, scale, bias, running_mean, running_var, st.training, l.momentum, l.epsilon
    )
    σ = NNlib.fast_act(l.activation, Z)
    Y = σ === identity ? Z : σ.(Z)
    return Y, update_state(l, st, stats)
end

"""
    QuireLayerNorm(shape, activation=identity; posit=Posit{32,2}, epsilon=1f-5, dims=Colon(),
                   affine=True(), init_bias=zeros32, init_scale=ones32)

A layer normalization layer evaluated in posit arithmetic with a quire. The input is
normalised over the dimensions `dims` as

    y = activation.(scale .* (x .- μ) ./ sqrt.(σ² .+ epsilon) .+ bias)

where `μ` and `σ²` are the mean and variance over `dims`. They are computed separately for
every index outside `dims`. `scale` and `bias` broadcast against `x`.

Every sum (the mean, the variance, and every entry of `scale .* (x .- μ) ./ sqrt.(σ² .+
epsilon) .+ bias`) is accumulated exactly in a quire and rounded once. Divisions by the
number of entries `n` are multiplications by the posit `1 / posit(n)`. For the mean this
multiplication happens inside the quire, before the rounding. For the variance it happens
after the rounding, since the quire only holds products of two posits. The steps in between
(`σ² + epsilon`, the square root and the division by it) are posit operations, as is the
activation. See [`quire_layernorm`](@ref) for the details and the gradients.

Arguments, keywords and parameters match Lux's `LayerNorm`, plus `posit`.

## Arguments

  - `shape`: the shape of `scale` and `bias` without their trailing 1, as for `LayerNorm`
  - `activation`: activation function

## Keyword Arguments

  - `posit`: posit type for the parameters and arithmetic. It must have a quire in
    UniversalNumbers: `Posit{8,0}`, `Posit{8,1}`, `Posit{8,2}`, `Posit{12,1}`,
    `Posit{16,1}`, `Posit{16,2}`, `Posit{19,2}`, `Posit{19,3}`, `Posit{32,2}`,
    `Posit{64,2}` or `Posit{64,3}`.
  - `dims`: the dimensions to normalise over, as for `LayerNorm`. The default `Colon()`
    normalises over the whole input, the batch dimension included, as Lux's `LayerNorm`
    does. For the per-token normalization of a transformer, on `(features, tokens, batch)`
    input, use `shape=(features, 1)` and `dims=1`. With `dims=nothing`, the dimensions are
    the leading `ndims(x) - length(shape) - 1` ones.
  - `epsilon`: as for `LayerNorm`. It is rounded to `posit` when the layer runs, so in 8-bit
    posits `epsilon=1f-5` becomes `2^-16` (`Posit{8,2}`) or `1/64` (`Posit{8,0}`).
  - `affine`, `init_bias`, `init_scale`: as for `LayerNorm`. Initialisation runs exactly as
    it does for `LayerNorm` and the result is rounded to `posit`.

## Input

  - `x`, normalised over `dims`. Inputs of other element types are rounded to `posit` first.
    With `affine=true`, `ndims(x)` must be `length(shape) + 1` (larger if `dims=nothing`), and
    every size in `shape` must be 1 or the size of `x` in that dimension, as for `LayerNorm`.

## Returns

  - AbstractArray with element type `posit` and the size of `x`
  - Empty `NamedTuple()`

## Parameters

  - `affine=true`: `scale` and `bias`, each of shape `(shape..., 1)`
  - `affine=false`: empty `NamedTuple()`

Parameters are stored as `posit`. Parameters of another element type (e.g. Float32 master
weights) are also accepted: they are rounded to `posit` on each forward pass, and their
gradients come back in their own element type.
"""
@concrete struct QuireLayerNorm{P<:Posit} <: AbstractLuxLayer
    shape
    activation
    epsilon <: Real
    init_bias
    init_scale
    dims
    affine <: StaticBool
end

has_affine(l::QuireLayerNorm) = dynamic(l.affine)

function Base.show(io::IO, l::QuireLayerNorm{P}) where {P}
    print(io, "QuireLayerNorm($(l.shape)")
    (l.activation == identity) || print(io, ", $(l.activation)")
    print(io, ", affine=$(has_affine(l)), dims=$(l.dims)")
    print(io, ", posit=", posit_string(P))
    return print(io, ")")
end

function QuireLayerNorm(
    shape,
    activation=identity;
    posit::Type{<:Posit}=Posit{32,2},
    epsilon=1.0f-5,
    dims=Colon(),
    affine::Union{Bool,StaticBool}=True(),
    init_bias=zeros32,
    init_scale=ones32,
)
    return QuireLayerNorm{posit_type(posit)}(
        shape, activation, epsilon, init_bias, init_scale, dims, static(affine)
    )
end

# The equivalent Lux LayerNorm.
function lux_layernorm(l::QuireLayerNorm)
    return LayerNorm(l.shape, l.activation;
        l.epsilon, l.dims, l.affine, l.init_bias, l.init_scale)
end

function LuxCore.initialparameters(rng::AbstractRNG, l::QuireLayerNorm{P}) where {P}
    return round_arrays(P, LuxCore.initialparameters(rng, lux_layernorm(l)))
end

LuxCore.parameterlength(l::QuireLayerNorm) = has_affine(l) * 2 * prod(l.shape)
LuxCore.statelength(::QuireLayerNorm) = 0

LuxCore.outputsize(::QuireLayerNorm, x::AbstractArray, ::AbstractRNG) = size(x)[1:(end - 1)]

function (l::QuireLayerNorm{P})(x::AbstractArray, ps, st::NamedTuple) where {P}
    scale, bias = layernorm_parameters(l, ps)
    Z = quire_layernorm(to_posit(P, x), scale, bias, l.dims, l.epsilon)
    return activate(l, Z), st
end

# The scale and bias as posits, or `nothing` without `affine`.
function layernorm_parameters(l::QuireLayerNorm{P}, ps) where {P}
    has_affine(l) || return nothing, nothing
    return to_posit(P, ps.scale), to_posit(P, ps.bias)
end

function activate(l::QuireLayerNorm, Z::AbstractArray)
    σ = NNlib.fast_act(l.activation, Z)
    return σ === identity ? Z : σ.(Z)
end
