# The models train.jl compares, each in two replicas: one without quire layers, built from
# Lux layers only, and one with QuireLayers' quire layers in place of the Lux layers they
# have a counterpart for. `MODELS` lists them by the name train.jl's --model option takes.
#
#   lenet5               LeNet-5. Conv, MeanPool and Dense become QuireConv, QuireMeanPool
#                        and QuireDense.
#   small-dropout-nin    SmallDropoutNIN, a small network-in-network with dropout. Conv,
#                        GlobalMeanPool and Dense become QuireConv, QuireGlobalMeanPool and
#                        QuireDense.
#   small-batchnorm-nin  SmallBatchNormNIN, the same network with batch normalization in
#                        place of dropout. Conv, BatchNorm, GlobalMeanPool and Dense become
#                        QuireConv, QuireBatchNorm, QuireGlobalMeanPool and QuireDense.
#
# Dropout, FlattenLayer and softmax have no quire version and are the same in both
# replicas.
#
# All models are meant to run entirely in one number type. The Lux layers compute in the
# element type of their parameters, states and input (see `to_eltype`); the quire layers
# compute in the posit they are built with, which must be that same type. Mean pooling also
# keeps LeNet-5 working with posits: NNlib's max pool starts from `typemin(T)`, which
# UniversalNumbers does not define for posits.

using Lux: Lux, BatchNorm, Chain, Conv, Dense, Dropout, FlattenLayer, GlobalMeanPool,
    MeanPool, relu, softmax
using NNlib: NNlib
using QuireLayers: QuireBatchNorm, QuireConv, QuireDense, QuireGlobalMeanPool, QuireMeanPool
using UniversalNumbers: Posit, Takum

# NNlib's `softmax` subtracts the maximum of each column, which `NNlib.fast_maximum` finds by
# starting from `-Inf`. That is NaR in a posit, so every output of `softmax` would be NaR.
# These methods start from the most negative finite value instead.
NNlib.fast_maximum(x::AbstractArray{T}; dims) where {T<:Posit} = @fastmath reduce(max, x; dims, init = -floatmax(T))
NNlib.fast_maximum(x::AbstractArray{T}; dims) where {T<:Takum} = @fastmath reduce(max, x; dims, init = -floatmax(T))

# ---------------------------------------------------------------------------------------
# LeNet-5
#
# The layout follows LeCun et al. (1998): the first convolution is padded by 2 so a 28×28
# MNIST digit is seen with the paper's 32×32 geometry, giving 16 feature maps of 5×5
# (400 features) going into the fully connected head 400 → 120 → 84 → 10. Subsampling is
# average pooling, as in the paper; the activations are ReLU, as in most modern replicas.
# The model outputs logits.

"""
    lenet5(conv, fc)

LeNet-5 for 28×28×1 inputs in WHCN layout, producing 10 logits per image.
`conv(kernel, in => out, activation; kwargs...)` builds each convolution and
`fc(in => out, activation)` each fully connected layer.

Layer names follow the paper. `f5` is the paper's C5: a 5×5 convolution over 5×5 maps,
which is the same thing as a fully connected layer.
"""
function lenet5(conv, fc, mn)
    return Chain(;
        c1=conv((5, 5), 1 => 6, relu; pad=2),  # 28×28×1 → 28×28×6
        s2=mn((2, 2)),                    # → 14×14×6
        c3=conv((5, 5), 6 => 16, relu),         # → 10×10×16
        s4=mn((2, 2)),                    # → 5×5×16
        flatten=FlattenLayer(),                 # → 400
        f5=fc(400 => 120, relu),
        f6=fc(120 => 84, relu),
        output=fc(84 => 10, identity),
    )
end

"""
    lenet5_dense()

LeNet-5 built from Lux's `Conv` and `Dense`. Its arithmetic is that of its parameters and
input: with posit parameters every multiply and add is rounded to the posit type.
"""
lenet5_dense() = lenet5(Conv, Dense, MeanPool)

"""
    lenet5_quire(; posit=Posit{32,2})

LeNet-5 built from `QuireConv` and `QuireDense`, which accumulate each dot product exactly
in a quire and round once per output entry.
"""
function lenet5_quire(; posit=Posit{32,2})
    conv(kernel, mapping, act; kwargs...) = QuireConv(kernel, mapping, act; posit, kwargs...)
    fc(mapping, act) = QuireDense(mapping, act; posit)
    mn(mapping) = QuireMeanPool(mapping; posit)
    return lenet5(conv, fc, mn)
end

# ---------------------------------------------------------------------------------------
# Small network-in-network models
#
# Three NIN blocks, each a 3×3 convolution with stride 2 followed by two 1×1 convolutions,
# take a 28×28 MNIST digit to 14×14×16, 7×7×32 and 4×4×64. A global mean pool gives 64
# features, and a fully connected layer and a softmax turn them into class probabilities.
# The models output probabilities, not logits.

"""
    LUX_LAYERS
    quire_layers(posit)

The constructors the NIN models build their layers from: `conv`, `batchnorm`,
`globalmeanpool` and `dense`. `LUX_LAYERS` holds Lux's `Conv`, `BatchNorm`,
`GlobalMeanPool` and `Dense`. `quire_layers(posit)` holds `QuireConv`, `QuireBatchNorm`,
`QuireGlobalMeanPool` and `QuireDense`, all in `posit`. Pass either as the `layers`
keyword of `NINBlock`, `SmallDropoutNIN` and `SmallBatchNormNIN`.
"""
const LUX_LAYERS = (; conv=Conv, batchnorm=BatchNorm, globalmeanpool=GlobalMeanPool, dense=Dense)

function quire_layers(posit)
    return (;
        conv=(args...; kwargs...) -> QuireConv(args...; posit, kwargs...),
        batchnorm=(args...; kwargs...) -> QuireBatchNorm(args...; posit, kwargs...),
        globalmeanpool=() -> QuireGlobalMeanPool(; posit),
        dense=(args...; kwargs...) -> QuireDense(args...; posit, kwargs...),
    )
end

"""
    NINBlock(k, in_chs, out_chs, activation, stride, pad; layers=LUX_LAYERS)

A `k`×`k` convolution from `in_chs` to `out_chs` channels with the given stride and padding,
followed by two 1×1 convolutions over `out_chs` channels, all with `activation`. The
convolutions are built with `layers.conv`.
"""
function NINBlock(k::Integer, in_chs::Integer, out_chs::Integer, activation::Function, stride::Integer, pad::Integer; layers=LUX_LAYERS)
    (; conv) = layers
    return Chain(
        conv((k, k), in_chs => out_chs, activation; stride = stride, pad = pad),
        conv((1, 1), out_chs => out_chs, activation; stride = 1),
        conv((1, 1), out_chs => out_chs, activation; stride = 1)
    )
end

"""
    SmallDropoutNIN(targets, in_chs=1; layers=LUX_LAYERS)

Three `NINBlock`s, each followed by `Dropout(0.5)`, then a global mean pool and a fully
connected layer to `targets` outputs, and a softmax. With the default `layers` it is built
from Lux layers only; with `layers=quire_layers(posit)` from quire layers wherever
QuireLayers has one.
"""
function SmallDropoutNIN(targets::Integer, in_chs::Integer = 1; layers=LUX_LAYERS)
    (; globalmeanpool, dense) = layers
    return Chain(
        Chain(
            NINBlock(3, in_chs, 16, relu, 2, 1; layers),
            Dropout(0.5),
            NINBlock(3, 16, 32, relu, 2, 1; layers),
            Dropout(0.5),
            NINBlock(3, 32, 64, relu, 2, 1; layers),
            Dropout(0.5),
        ),
        globalmeanpool(),
        FlattenLayer(),
        dense(64 => targets),
        softmax
    )
end

"""
    SmallBatchNormNIN(targets, in_chs=1; layers=LUX_LAYERS)

`SmallDropoutNIN` with `BatchNorm` in place of each `Dropout`.
"""
function SmallBatchNormNIN(targets::Integer, in_chs::Integer = 1; layers=LUX_LAYERS)
    (; batchnorm, globalmeanpool, dense) = layers
    return Chain(
        Chain(
            NINBlock(3, in_chs, 16, relu, 2, 1; layers),
            batchnorm(16),
            NINBlock(3, 16, 32, relu, 2, 1; layers),
            batchnorm(32),
            NINBlock(3, 32, 64, relu, 2, 1; layers),
            batchnorm(64),
        ),
        globalmeanpool(),
        FlattenLayer(),
        dense(64 => targets),
        softmax
    )
end

# ---------------------------------------------------------------------------------------

"""
    MODELS

The models train.jl can compare, by the name its `--model` option takes. Each entry has:

  - `title`: the model's name for printing
  - `no_quire()`: builds the model from Lux layers only
  - `quire(posit)`: builds it with quire layers in `posit`
  - `output`: `:logits` or `:probabilities` (the model ends in a softmax), which decides how
    train.jl computes the loss
"""
const MODELS = Dict(
    "lenet5" => (;
        title="LeNet-5",
        no_quire=lenet5_dense,
        quire=posit -> lenet5_quire(; posit),
        output=:logits,
    ),
    "small-dropout-nin" => (;
        title="SmallDropoutNIN",
        no_quire=() -> SmallDropoutNIN(10),
        quire=posit -> SmallDropoutNIN(10; layers=quire_layers(posit)),
        output=:probabilities,
    ),
    "small-batchnorm-nin" => (;
        title="SmallBatchNormNIN",
        no_quire=() -> SmallBatchNormNIN(10),
        quire=posit -> SmallBatchNormNIN(10; layers=quire_layers(posit)),
        output=:probabilities,
    ),
)

"""
    flat_layers(model::Chain, ps, st) -> Vector

The layers of `model` in the order they run, with nested `Chain`s expanded. Each entry has
the layer's `path` in the model (e.g. `"layer_1.layer_3.layer_2"`, or `"c1"` in LeNet-5),
the `layer` itself, and its parameters `ps` and state `st`.
"""
function flat_layers(model::Chain, ps, st, prefix="")
    layers = NamedTuple[]
    for name in keys(model.layers)
        layer, path = model.layers[name], prefix * string(name)
        if layer isa Chain
            append!(layers, flat_layers(layer, ps[name], st[name], path * "."))
        else
            push!(layers, (; path, layer, ps=ps[name], st=st[name]))
        end
    end
    return layers
end

"""
    layer_name(layer)

The name of a layer's type, e.g. `"QuireConv"`, or the name of the function a
`WrappedFunction` wraps, e.g. `"softmax"`.
"""
layer_name(layer) = string(nameof(typeof(layer)))
layer_name(layer::Lux.WrappedFunction) = string(layer.func)

"""
    to_eltype(T, ps)

Convert every array in `ps`, a model's parameters or states, to element type `T`, and
leave everything else (`Val`s, random number generators) as it is. Lux initialises `Conv`
and `Dense` in Float32, and `BatchNorm`'s running statistics too. The quire layers round
the same values to their posit. So with the same RNG both replicas end up with identical
parameters and states of type `T`.
"""
to_eltype(::Type{T}, ps::NamedTuple) where {T} = map(p -> to_eltype(T, p), ps)
to_eltype(::Type{T}, p::AbstractArray) where {T} = T.(p)
to_eltype(::Type, x) = x
