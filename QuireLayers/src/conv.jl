"""
    QuireConv(k::NTuple{N,Integer}, (in_chs => out_chs)::Pair{<:Integer,<:Integer},
              activation=identity; posit=Posit{32,2}, init_weight=nothing,
              init_bias=nothing, stride=1, pad=0, dilation=1, groups=1, use_bias=True(),
              cross_correlation=False())

A convolutional layer evaluated in posit arithmetic with a quire. The forward pass is
`y = activation.(conv(x, weight) .+ bias)`, where every entry of `conv(x, weight) .+ bias`
is accumulated exactly in a quire and rounded to `posit` once (see [`quire_conv`](@ref)).
The activation is then applied elementwise in posit arithmetic.

Arguments and keywords match Lux's `Conv`, plus `posit`. As for `Conv`, data is laid out
as `(spatial..., channels, batch)` (WHCN for 2D), and the layer performs a true convolution
unless `cross_correlation=true`.

## Arguments

  - `k`: size of the convolution kernel, e.g. `(5, 5)` for a 2D convolution
  - `in_chs`: number of input channels
  - `out_chs`: number of output channels
  - `activation`: activation function

## Keyword Arguments

  - `posit`: posit type for the parameters and arithmetic. It must have a quire in
    UniversalNumbers: `Posit{8,0}`, `Posit{8,1}`, `Posit{8,2}`, `Posit{12,1}`,
    `Posit{16,1}`, `Posit{16,2}`, `Posit{19,2}`, `Posit{19,3}`, `Posit{32,2}`,
    `Posit{64,2}` or `Posit{64,3}`.
  - `stride`, `pad`, `dilation`, `groups`, `cross_correlation`: as for `Conv`, including
    `pad=SamePad()` and asymmetric padding.
  - `init_weight`, `init_bias`, `use_bias`: as for `Conv`. Initialisation runs exactly as it
    does for `Conv` and the result is rounded to `posit`, so a `QuireConv` and a `Conv` set
    up with the same RNG start from the same weights up to posit rounding.

## Input

  - `x` with `ndims(x) == N + 2` and `size(x, N + 1) == in_chs`. Inputs of other element
    types are rounded to `posit` first.

## Returns

  - AbstractArray with element type `posit` and size `(O_1, ..., O_N, out_chs, batch)`,
    with the same output sizes `O_i` as `Conv`
  - Empty `NamedTuple()`

## Parameters

  - `weight`: convolution kernel of size `(k..., in_chs ÷ groups, out_chs)`
  - `bias`: bias of size `(out_chs,)` (present if `use_bias=true`)

Parameters are stored as `posit`. Parameters of another element type (e.g. Float32 master
weights) are also accepted: they are rounded to `posit` on each forward pass, and their
gradients come back in their own element type.
"""
@concrete struct QuireConv{P<:Posit} <: AbstractLuxLayer
    activation
    in_chs <: Integer
    out_chs <: Integer
    kernel_size <: Tuple{Vararg{Integer}}
    stride <: Tuple{Vararg{Integer}}
    pad <: Tuple{Vararg{Integer}}
    dilation <: Tuple{Vararg{Integer}}
    groups <: Integer
    init_weight
    init_bias
    use_bias <: StaticBool
    cross_correlation <: StaticBool
end

has_bias(c::QuireConv) = dynamic(c.use_bias)

# Lux's way of printing a stride, padding or dilation: `2` if every entry is 2.
tuple_string(t::Tuple) = allequal(t) ? string(first(t)) : string(t)

function Base.show(io::IO, c::QuireConv{P}) where {P}
    print(io, "QuireConv(", c.kernel_size, ", ", c.in_chs, " => ", c.out_chs)
    c.activation == identity || print(io, ", ", c.activation)
    all(==(0), c.pad) || print(io, ", pad=", tuple_string(c.pad))
    all(==(1), c.stride) || print(io, ", stride=", tuple_string(c.stride))
    all(==(1), c.dilation) || print(io, ", dilation=", tuple_string(c.dilation))
    c.groups == 1 || print(io, ", groups=", c.groups)
    has_bias(c) || print(io, ", use_bias=false")
    dynamic(c.cross_correlation) && print(io, ", cross_correlation=true")
    print(io, ", posit=", posit_string(P))
    return print(io, ")")
end

function QuireConv(
    k::Tuple{Vararg{Integer}},
    ch::Pair{<:Integer,<:Integer},
    activation=identity;
    posit::Type{<:Posit}=Posit{32,2},
    init_weight=nothing,
    init_bias=nothing,
    stride=1,
    pad=0,
    dilation=1,
    groups=1,
    use_bias::Union{Bool,StaticBool}=True(),
    cross_correlation::Union{Bool,StaticBool}=False(),
)
    # Let Conv validate the arguments and expand stride, pad (including SamePad()) and
    # dilation to tuples, so they mean exactly what they mean for Conv.
    c = Conv(k, ch, activation;
        init_weight, init_bias, stride, pad, dilation, groups, use_bias, cross_correlation)
    return QuireConv{posit_type(posit)}(
        c.activation, c.in_chs, c.out_chs, c.kernel_size, c.stride, c.pad, c.dilation,
        c.groups, c.init_weight, c.init_bias, c.use_bias, c.cross_correlation,
    )
end

# The equivalent Lux Conv.
function lux_conv(c::QuireConv)
    return Conv(c.kernel_size, c.in_chs => c.out_chs, c.activation;
        c.init_weight, c.init_bias, c.stride, c.pad, c.dilation, c.groups, c.use_bias,
        c.cross_correlation)
end

function LuxCore.initialparameters(rng::AbstractRNG, c::QuireConv{P}) where {P}
    # Initialise exactly as the equivalent Conv would, then round to posit.
    return map(x -> to_posit(P, x), LuxCore.initialparameters(rng, lux_conv(c)))
end

function LuxCore.parameterlength(c::QuireConv)
    return prod(c.kernel_size) * c.in_chs * c.out_chs ÷ c.groups + has_bias(c) * c.out_chs
end
LuxCore.statelength(::QuireConv) = 0

weight_size(c::QuireConv) = (c.kernel_size..., c.in_chs ÷ c.groups, c.out_chs)

function conv_dims(c::QuireConv, x_size::Dims, w_size::Dims)
    return DenseConvDims(x_size, w_size;
        c.stride, padding=c.pad, c.dilation, c.groups,
        flipkernel=dynamic(c.cross_correlation))
end

function LuxCore.outputsize(c::QuireConv, x::AbstractArray, ::AbstractRNG)
    return (NNlib.output_size(conv_dims(c, size(x), weight_size(c)))..., c.out_chs)
end

function (c::QuireConv{P})(x::AbstractArray, ps, st::NamedTuple) where {P}
    weight = to_posit(P, ps.weight)
    bias = has_bias(c) ? to_posit(P, ps.bias) : nothing
    X = to_posit(P, x)
    cdims = conv_dims(c, size(X), size(weight))
    Z = quire_conv(X, weight, cdims, bias)
    σ = NNlib.fast_act(c.activation, Z)
    Y = σ === identity ? Z : σ.(Z)
    return Y, st
end
