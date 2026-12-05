"""
    QuireMeanPool(window::NTuple{N,Integer}; posit=Posit{32,2}, stride=window, pad=0,
                  dilation=1)

A mean pooling layer evaluated in posit arithmetic with a quire. Every block of size
`window` is replaced by its mean: each entry of the block is multiplied by the posit
reciprocal `r = 1 / posit(n)` of the number of entries `n` of the window, the products are
accumulated exactly in a quire, and the result is rounded once (see
[`quire_meanpool`](@ref)).

Arguments and keywords match Lux's `MeanPool`, plus `posit`. As for `MeanPool`, data is laid
out as `(spatial..., channels, batch)` (WHCN for 2D), every channel is pooled on its own,
and the layer has no parameters and no state.

When `r` is exactly `1 / n`, as for a `(2, 2)` window, the output is the mean of the block
rounded once. Otherwise `r` is `1 / n` rounded in posit arithmetic, and the output is the
exact sum times `r`, rounded once.

## Arguments

  - `window`: size of the pooling window, e.g. `(2, 2)` for 2D pooling

## Keyword Arguments

  - `posit`: posit type for the arithmetic. It must have a quire in UniversalNumbers:
    `Posit{8,0}`, `Posit{8,1}`, `Posit{8,2}`, `Posit{12,1}`, `Posit{16,1}`, `Posit{16,2}`,
    `Posit{19,2}`, `Posit{19,3}`, `Posit{32,2}`, `Posit{64,2}` or `Posit{64,3}`.
  - `stride`, `dilation`: a single integer or a tuple of `N` integers, as for `MeanPool`.
    The default stride is `window`, so the windows tile the input without overlapping.
  - `pad`: as for `MeanPool`: a single integer for equal padding all around, a tuple of `N`
    integers for the same padding at the begin and end of each spatial dimension, a tuple
    of `2N` integers for asymmetric padding, or `SamePad()` for an output size of
    `size(x, d) / stride`, rounded up. Padded entries are zero and count as entries of the
    window.

## Input

  - `x` with `ndims(x) == N + 2`. Inputs of other element types are rounded to `posit`
    first.

## Returns

  - AbstractArray with element type `posit` and size `(O_1, ..., O_N, channels, batch)`,
    with the same output sizes `O_i` as `MeanPool`
  - Empty `NamedTuple()`
"""
@concrete struct QuireMeanPool{P<:Posit} <: AbstractLuxLayer
    kernel_size <: Tuple{Vararg{Integer}}
    stride <: Tuple{Vararg{Integer}}
    pad <: Tuple{Vararg{Integer}}
    dilation <: Tuple{Vararg{Integer}}
end

function Base.show(io::IO, m::QuireMeanPool{P}) where {P}
    print(io, "QuireMeanPool(", m.kernel_size)
    all(==(0), m.pad) || print(io, ", pad=", tuple_string(m.pad))
    m.stride == m.kernel_size || print(io, ", stride=", tuple_string(m.stride))
    all(==(1), m.dilation) || print(io, ", dilation=", tuple_string(m.dilation))
    print(io, ", posit=", posit_string(P))
    return print(io, ")")
end

# A stride, padding or dilation: one integer for every one of `n` entries, or a tuple.
expand_tuple(x::Integer, n) = ntuple(Returns(Int(x)), n)
expand_tuple(x::Tuple{Vararg{Integer}}, _) = map(Int, x)

# `SamePad()`: pad each dimension by `(window - 1) * dilation` in total, the larger half
# first, which makes the output size the input size divided by the stride, rounded up.
function same_padding(window::NTuple{N,Int}, dilation::NTuple{N,Int}) where {N}
    total = (window .- 1) .* dilation
    return ntuple(i -> (isodd(i) ? cld : fld)(total[(i + 1) ÷ 2], 2), 2N)
end

function QuireMeanPool(
    window::Tuple{Vararg{Integer}};
    posit::Type{<:Posit}=Posit{32,2},
    stride=window,
    pad=0,
    dilation=1,
)
    N = length(window)
    window = map(Int, window)
    stride = expand_tuple(stride, N)
    dilation = expand_tuple(dilation, N)
    length(stride) == N ||
        throw(DimensionMismatch("stride $stride needs $N entries for the window $window"))
    length(dilation) == N ||
        throw(DimensionMismatch("dilation $dilation needs $N entries for the window $window"))
    # As in MeanPool, a tuple is kept as given: `N` entries (the same padding at both ends
    # of a dimension) or `2N` entries (begin and end of every dimension).
    pad = pad isa SamePad ? same_padding(window, dilation) : expand_tuple(pad, 2N)
    length(pad) in (N, 2N) ||
        throw(DimensionMismatch("pad $pad needs $N or $(2N) entries for the window $window"))
    return QuireMeanPool{posit_type(posit)}(window, stride, pad, dilation)
end

function pool_dims(m::QuireMeanPool, x_size::Dims)
    return PoolDims(x_size, m.kernel_size; m.stride, padding=m.pad, m.dilation)
end

function LuxCore.outputsize(m::QuireMeanPool, x::AbstractArray, ::AbstractRNG)
    return (NNlib.output_size(pool_dims(m, size(x)))..., size(x, ndims(x) - 1))
end

function (m::QuireMeanPool{P})(x::AbstractArray, _, st::NamedTuple) where {P}
    X = to_posit(P, x)
    return quire_meanpool(X, pool_dims(m, size(X))), st
end

"""
    QuireAdaptiveMeanPool(output_size::NTuple{N,Integer}; posit=Posit{32,2})

An adaptive mean pooling layer evaluated in posit arithmetic with a quire. It picks the
pooling window from the size of its input so that the output has
`size(y)[1:N] == output_size`, then pools like [`QuireMeanPool`](@ref): each entry of a
window is multiplied by the posit reciprocal `r = 1 / posit(n)` of the number of entries `n`
of the window, the products are accumulated exactly in a quire, and the result is rounded
once (see [`quire_meanpool`](@ref)).

The windows are those of Lux's `AdaptiveMeanPool`. For an input of spatial size `I_d` and an
output size `O_d`, dimension `d` is pooled with

    stride = I_d ÷ O_d
    window = I_d - (O_d - 1) * stride

and no padding or dilation. All windows have the same size; they tile the input when `O_d`
divides `I_d` and overlap otherwise. For example, a `7 × 9` input pooled to `(3, 3)` has
`3 × 3` windows with stride `(2, 3)`, and pooling to `(1, 1)` averages each channel over
the whole input.

As for `QuireMeanPool`, the output is the mean of the window rounded once when `r` is
exactly `1 / n`, and otherwise the exact sum times `r`, rounded once. Since the window grows
with the input, `n` can be large, and in 8-bit posits `r` can then be far from `1 / n`: a
global mean over `7 × 7` entries has `r * n == 0.96` at `Posit{8,2}` and `0.77` at
`Posit{8,0}`.

The layer has no parameters and no state. Data is laid out as `(spatial..., channels,
batch)` (WHCN for 2D) and every channel is pooled on its own.

## Arguments

  - `output_size`: size of the first `N` dimensions of the output, e.g. `(4, 4)` for 2D
    pooling. Every entry must be positive.

## Keyword Arguments

  - `posit`: posit type for the arithmetic. It must have a quire in UniversalNumbers:
    `Posit{8,0}`, `Posit{8,1}`, `Posit{8,2}`, `Posit{12,1}`, `Posit{16,1}`, `Posit{16,2}`,
    `Posit{19,2}`, `Posit{19,3}`, `Posit{32,2}`, `Posit{64,2}` or `Posit{64,3}`.

## Input

  - `x` with `ndims(x) == N + 2` and `size(x, d) >= output_size[d]` for each spatial
    dimension `d`. Inputs of other element types are rounded to `posit` first.

## Returns

  - AbstractArray with element type `posit` and size `(output_size..., channels, batch)`
  - Empty `NamedTuple()`
"""
@concrete struct QuireAdaptiveMeanPool{P<:Posit} <: AbstractLuxLayer
    out_size <: Tuple{Vararg{Integer}}
end

function Base.show(io::IO, m::QuireAdaptiveMeanPool{P}) where {P}
    return print(io, "QuireAdaptiveMeanPool(", m.out_size, ", posit=", posit_string(P), ")")
end

function QuireAdaptiveMeanPool(
    output_size::Tuple{Vararg{Integer}}; posit::Type{<:Posit}=Posit{32,2}
)
    all(>(0), output_size) ||
        throw(ArgumentError("output size $output_size must have positive entries"))
    return QuireAdaptiveMeanPool{posit_type(posit)}(map(Int, output_size))
end

# The windows for an input of size `x_size`: stride `I ÷ O` and window `I - (O - 1) * stride`
# in each spatial dimension, as in Lux's `AdaptiveMeanPool`.
function pool_dims(m::QuireAdaptiveMeanPool, x_size::Dims)
    N = length(m.out_size)
    length(x_size) == N + 2 ||
        throw(DimensionMismatch("QuireAdaptiveMeanPool$((m.out_size,)) needs an input with $(N + 2) dimensions, got one of size $x_size"))
    in_size = ntuple(d -> x_size[d], N)
    all(map(>=, in_size, m.out_size)) ||
        throw(DimensionMismatch("QuireAdaptiveMeanPool$((m.out_size,)) cannot pool an input of size $x_size: its spatial size is smaller than the output size"))
    stride = map(÷, in_size, m.out_size)
    window = map((i, o, s) -> i - (o - 1) * s, in_size, m.out_size, stride)
    return PoolDims(x_size, window; stride, padding=0, dilation=1)
end

function LuxCore.outputsize(m::QuireAdaptiveMeanPool, x::AbstractArray, ::AbstractRNG)
    return (NNlib.output_size(pool_dims(m, size(x)))..., size(x, ndims(x) - 1))
end

function (m::QuireAdaptiveMeanPool{P})(x::AbstractArray, _, st::NamedTuple) where {P}
    X = to_posit(P, x)
    return quire_meanpool(X, pool_dims(m, size(X))), st
end

"""
    QuireGlobalMeanPool(; posit=Posit{32,2})

A global mean pooling layer evaluated in posit arithmetic with a quire. It replaces every
channel of every sample by the mean of all its `n` entries, so an input of size
`(I_1, ..., I_N, channels, batch)` gives an output of size `(1, ..., 1, channels, batch)`. As
for [`QuireMeanPool`](@ref), each entry is multiplied by the posit reciprocal
`r = 1 / posit(n)`, the products are accumulated exactly in a quire, and the result is
rounded once (see [`quire_meanpool`](@ref)).

The pooling is that of Lux's `GlobalMeanPool`, which runs `NNlib.meanpool` with one window
as large as the input: `n = I_1 * ... * I_N`, with no padding. Like `QuireAdaptiveMeanPool`,
it takes inputs of any spatial size.

The output is the mean rounded once when `r` is exactly `1 / n` (`n` a power of two, as for
an `8 × 8` input). Otherwise it is the exact sum times `r`, rounded once. Global windows are
large, and in 8-bit posits `r` can be far from `1 / n`: `r * n` is 0.96 for a `7 × 7` input
at `Posit{8,2}` and 1.15 for `28 × 28`. `Posit{8,0}` saturates at 64, so every larger `n` is
divided by 64: `r * n` is 3.06 for `14 × 14` and 12.25 for `28 × 28`.

The layer has no parameters and no state. Data is laid out as `(spatial..., channels,
batch)` (WHCN for 2D) and every channel is pooled on its own.

## Keyword Arguments

  - `posit`: posit type for the arithmetic. It must have a quire in UniversalNumbers:
    `Posit{8,0}`, `Posit{8,1}`, `Posit{8,2}`, `Posit{12,1}`, `Posit{16,1}`, `Posit{16,2}`,
    `Posit{19,2}`, `Posit{19,3}`, `Posit{32,2}`, `Posit{64,2}` or `Posit{64,3}`.

## Input

  - `x` with `ndims(x) >= 3`: at least one spatial dimension, then channels and batch.
    Inputs of other element types are rounded to `posit` first.

## Returns

  - AbstractArray with element type `posit` and size `(1, ..., 1, channels, batch)`
  - Empty `NamedTuple()`
"""
struct QuireGlobalMeanPool{P<:Posit} <: AbstractLuxLayer end

function Base.show(io::IO, ::QuireGlobalMeanPool{P}) where {P}
    return print(io, "QuireGlobalMeanPool(posit=", posit_string(P), ")")
end

function QuireGlobalMeanPool(; posit::Type{<:Posit}=Posit{32,2})
    return QuireGlobalMeanPool{posit_type(posit)}()
end

# One window covering all spatial dimensions of an input of size `x_size`, as in Lux's
# `GlobalMeanPool`.
function pool_dims(::QuireGlobalMeanPool, x_size::Dims)
    length(x_size) >= 3 ||
        throw(DimensionMismatch("QuireGlobalMeanPool needs an input with at least 3 dimensions (spatial..., channels, batch), got one of size $x_size"))
    return PoolDims(x_size, x_size[1:(end - 2)])
end

function LuxCore.outputsize(m::QuireGlobalMeanPool, x::AbstractArray, ::AbstractRNG)
    return (NNlib.output_size(pool_dims(m, size(x)))..., size(x, ndims(x) - 1))
end

function (m::QuireGlobalMeanPool{P})(x::AbstractArray, _, st::NamedTuple) where {P}
    X = to_posit(P, x)
    return quire_meanpool(X, pool_dims(m, size(X))), st
end

"""
    quire_second_dim_mean(x)

The mean of the posit array `x` over its second dimension, with that dimension dropped:
`dropdims(quire_mean(x; dims=2); dims=2)`. It is the quire version of the vision
transformer's token pooling `second_dim_mean(x) = dropdims(mean(x; dims=2); dims=2)` (used
when `pool=:mean`): an input of size `(embed, tokens, batch)` gives an output of size
`(embed, batch)`, each entry the mean over the tokens, accumulated exactly in a quire and
rounded once (see [`quire_mean`](@ref) for how `1 / tokens` enters the quire).

Like `second_dim_mean`, it is a plain function, used inside a model as
`WrappedFunction(quire_second_dim_mean)`. It has no `posit` keyword: `x` must already be a
posit array, such as the output of a quire layer, and the result has the same element type.
Any input with at least two dimensions works, and only the second one is removed.

Differentiable: the gradient for each entry of `x` is the cotangent of its mean divided by
the number of tokens, one posit division rounded once.
"""
quire_second_dim_mean(x::AbstractArray{<:Posit}) = dropdims(quire_mean(x; dims=2); dims=2)
