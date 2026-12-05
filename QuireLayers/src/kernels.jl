# Quire primitives shared by the layers in this package.
#
# Every output element is accumulated exactly in a quire and rounded to the posit
# type once, instead of once per multiply and once per add.

"""
    posit_type(P) -> DataType

Resolve a posit type such as `Posit{16,1}` to its concrete storage type
(`Posit{16,1,UInt16}`), checking that UniversalNumbers provides a quire for it.
"""
function posit_type(::Type{P}) where {P<:Posit}
    T = typeof(zero(P))
    quire_bits(T)  # throws if no quire is registered for this (N, ES)
    return T
end

posit_string(::Type{Posit{N,ES,BT}}) where {N,ES,BT} = "Posit{$N,$ES}"

"""
    to_posit(T, x)

Convert the array `x` to element type `T`, returning `x` itself when it already has that
element type. The pullback projects cotangents back onto `x`'s own element type, so a
Float32 input or parameter receives a Float32 gradient.
"""
to_posit(::Type{T}, x::AbstractArray{T}) where {T<:Posit} = x
to_posit(::Type{T}, x::AbstractArray) where {T<:Posit} = T.(x)

function ChainRulesCore.rrule(::typeof(to_posit), ::Type{T}, x::AbstractArray) where {T<:Posit}
    project_x = ProjectTo(x)
    to_posit_pullback(Δ) = (NoTangent(), NoTangent(), project_x(unthunk(Δ)))
    return to_posit(T, x), to_posit_pullback
end

"""
    reciprocal(T, n::Integer)

The reciprocal `1 / n` of a count `n` as a posit of type `T`, computed in posit arithmetic:
`n` is converted to `T` and `one(T)` is divided by it. Means in this package multiply every
entry by it inside a quire, so that the division is part of the exact accumulation.

Converting `n` rounds it if `T` cannot represent it, and in 8-bit posits that error can be
large (`Posit{8,2}(100352) == 65536`; `Posit{8,0}` saturates at 64).
"""
reciprocal(::Type{T}, n::Integer) where {T<:Posit} = one(T) / T(n)

"""
    quire_matmul(A, B, c=nothing)

Compute `A * B .+ c` for posit matrices `A` and `B` with every output element accumulated
exactly in a quire and rounded once. The optional vector `c` (e.g. a bias) is added to each
column inside the same quire, as the exact product `c[i] * 1`.

Differentiable via ChainRulesCore: the pullback computes `ΔA = ΔY * Bᵀ`, `ΔB = Aᵀ * ΔY` and
`Δc = sum(ΔY; dims=2)` with this same kernel, so gradients are also rounded once per entry.
"""
function quire_matmul(
    A::AbstractMatrix{T}, B::AbstractMatrix{T}, c::Union{Nothing,AbstractVector{T}}=nothing
) where {T<:Posit}
    size(A, 2) == size(B, 1) ||
        throw(DimensionMismatch("quire_matmul: A has size $(size(A)), B has size $(size(B))"))
    c === nothing || length(c) == size(A, 1) ||
        throw(DimensionMismatch("quire_matmul: c has length $(length(c)), expected $(size(A, 1))"))

    Y = Matrix{T}(undef, size(A, 1), size(B, 2))
    q = Quire(T)
    for j in axes(B, 2), i in axes(A, 1)
        clear!(q)
        for k in axes(A, 2)
            fma_product!(q, A[i, k], B[k, j])
        end
        c === nothing || fma_product!(q, c[i], one(T))
        Y[i, j] = T(q)  # the only rounding step
    end
    return Y
end

function ChainRulesCore.rrule(
    ::typeof(quire_matmul), A::AbstractMatrix{T}, B::AbstractMatrix{T}, c
) where {T<:Posit}
    Y = quire_matmul(A, B, c)
    project_A, project_B = ProjectTo(A), ProjectTo(B)
    function quire_matmul_pullback(Δ)
        ΔY = to_posit(T, unthunk(Δ))
        ΔA = @thunk project_A(quire_matmul(ΔY, transpose(B)))
        ΔB = @thunk project_B(quire_matmul(transpose(A), ΔY))
        # Row sums of ΔY, as a product with a column of ones.
        Δc = c === nothing ? NoTangent() :
            @thunk vec(quire_matmul(ΔY, ones(T, size(ΔY, 2), 1)))
        return NoTangent(), ΔA, ΔB, Δc
    end
    return Y, quire_matmul_pullback
end

# ----------------------------------------------------------------------------------------
# Convolution
#
# The geometry comes from NNlib's `DenseConvDims`, so stride, (asymmetric) padding,
# dilation, groups and kernel flipping mean exactly what they mean for `NNlib.conv` and
# Lux's `Conv`. In each spatial dimension, output position `o` and kernel offset `k` read
# input position
#
#     i = (o - 1) * stride + (k - 1) * dilation - pad_lo + 1
#
# and weight tap `k` (cross-correlation) or the mirrored tap `K - k + 1` (convolution,
# NNlib's default). Offsets that land in the padding read an implicit zero and are skipped.
#
# The forward pass and all three gradients are direct loops in which every entry is one
# quire accumulation, rounded once. (`quire_matmul` on an im2col matrix would give the
# forward pass, but the input gradient would then be summed back over overlapping windows in
# posit arithmetic, rounding more than once.)

struct ConvGeometry{N}
    input::CartesianIndices{N,NTuple{N,Base.OneTo{Int}}}
    output::CartesianIndices{N,NTuple{N,Base.OneTo{Int}}}
    taps::CartesianIndices{N,NTuple{N,Base.OneTo{Int}}}
    stride::NTuple{N,Int}
    dilation::NTuple{N,Int}
    pad_lo::NTuple{N,Int}
    mirror::Bool       # true for convolution, false for cross-correlation
    in_per_group::Int  # input channels seen by each output channel
    out_per_group::Int
end

function ConvGeometry(cdims::DenseConvDims{N}) where {N}
    padding = NNlib.padding(cdims)
    groups = NNlib.groupcount(cdims)
    return ConvGeometry{N}(
        CartesianIndices(NNlib.input_size(cdims)),
        CartesianIndices(NNlib.output_size(cdims)),
        CartesianIndices(NNlib.kernel_size(cdims)),
        NNlib.stride(cdims),
        NNlib.dilation(cdims),
        ntuple(d -> padding[2d - 1], N),
        !NNlib.flipkernel(cdims),  # NNlib's `flipkernel=true` means cross-correlation
        NNlib.channels_in(cdims) ÷ groups,
        NNlib.channels_out(cdims) ÷ groups,
    )
end

# Input position read by output position `o` at kernel offset `k`.
@inline function input_index(g::ConvGeometry, o::CartesianIndex, k::CartesianIndex)
    return CartesianIndex(
        map((o, k, s, d, p) -> (o - 1) * s + (k - 1) * d - p + 1,
            Tuple(o), Tuple(k), g.stride, g.dilation, g.pad_lo),
    )
end

# Output position that reads input position `i` at kernel offset `k`, or `nothing`.
@inline function output_index(g::ConvGeometry, i::CartesianIndex, k::CartesianIndex)
    t = map((i, k, d, p) -> i - 1 + p - (k - 1) * d, Tuple(i), Tuple(k), g.dilation, g.pad_lo)
    all(map((t, s) -> t >= 0 && t % s == 0, t, g.stride)) || return nothing
    o = CartesianIndex(map((t, s) -> t ÷ s + 1, t, g.stride))
    return o in g.output ? o : nothing
end

# Weight tap applied at kernel offset `k`.
@inline function weight_tap(g::ConvGeometry, k::CartesianIndex)
    g.mirror || return k
    return CartesianIndex(map((k, K) -> K - k + 1, Tuple(k), size(g.taps)))
end

# Index of the first input channel, minus one, of the group output channel `co` belongs to.
@inline group_offset(g::ConvGeometry, co) = ((co - 1) ÷ g.out_per_group) * g.in_per_group

function check_conv_sizes(x, w, cdims::DenseConvDims, b)
    M = ndims(x)
    in_chs, out_chs = NNlib.channels_in(cdims), NNlib.channels_out(cdims)
    size(x)[1:(M - 2)] == NNlib.input_size(cdims) && size(x, M - 1) == in_chs ||
        throw(DimensionMismatch("quire_conv: x has size $(size(x)), which does not match $cdims"))
    size(w) == (NNlib.kernel_size(cdims)..., in_chs ÷ NNlib.groupcount(cdims), out_chs) ||
        throw(DimensionMismatch("quire_conv: w has size $(size(w)), which does not match $cdims"))
    b === nothing || length(b) == out_chs ||
        throw(DimensionMismatch("quire_conv: b has length $(length(b)), expected $out_chs"))
    return nothing
end

"""
    quire_conv(x, w, cdims::DenseConvDims, b=nothing)

Compute `NNlib.conv(x, w, cdims)` for posit arrays `x` and `w`, plus `b[c]` on every entry of
output channel `c` if a bias vector `b` is given, with every output element accumulated
exactly in a quire and rounded once. The bias enters the same quire, as the exact product
`b[c] * 1`.

`x` has size `(spatial..., in_chs, batch)` and `w` has size
`(kernel..., in_chs ÷ groups, out_chs)`, as for `NNlib.conv`, with any number of spatial
dimensions. The result has size `(NNlib.output_size(cdims)..., out_chs, batch)`.

Differentiable via ChainRulesCore: the pullback computes the gradients for `x`, `w` and `b`
with quire kernels too, so every gradient entry is also rounded once.
"""
function quire_conv(
    x::AbstractArray{T,M},
    w::AbstractArray{T,M},
    cdims::DenseConvDims,
    b::Union{Nothing,AbstractVector{T}}=nothing,
) where {T<:Posit,M}
    check_conv_sizes(x, w, cdims, b)
    g = ConvGeometry(cdims)
    y = Array{T,M}(undef, size(g.output)..., size(w, M), size(x, M))
    q = Quire(T)
    for n in axes(x, M), co in axes(w, M), o in g.output
        offset = group_offset(g, co)
        clear!(q)
        for ci in 1:(g.in_per_group), k in g.taps
            i = input_index(g, o, k)
            i in g.input || continue  # padding
            fma_product!(q, w[weight_tap(g, k), ci, co], x[i, offset + ci, n])
        end
        b === nothing || fma_product!(q, b[co], one(T))
        y[o, co, n] = T(q)  # the only rounding step
    end
    return y
end

# Gradient for `x`: each input entry gathers the output entries that read it.
function ∇quire_conv_data(
    Δy::AbstractArray{T,M}, w::AbstractArray{T,M}, cdims::DenseConvDims
) where {T<:Posit,M}
    g = ConvGeometry(cdims)
    Δx = Array{T,M}(undef, size(g.input)..., NNlib.channels_in(cdims), size(Δy, M))
    q = Quire(T)
    for n in axes(Δx, M), c in axes(Δx, M - 1), i in g.input
        group, ci = divrem(c - 1, g.in_per_group)
        clear!(q)
        for co in (group * g.out_per_group) .+ (1:(g.out_per_group)), k in g.taps
            o = output_index(g, i, k)
            o === nothing && continue
            fma_product!(q, Δy[o, co, n], w[weight_tap(g, k), ci + 1, co])
        end
        Δx[i, c, n] = T(q)
    end
    return Δx
end

# Gradient for `w`: each weight entry sums over all output positions and the whole batch.
function ∇quire_conv_filter(
    x::AbstractArray{T,M}, Δy::AbstractArray{T,M}, cdims::DenseConvDims
) where {T<:Posit,M}
    g = ConvGeometry(cdims)
    Δw = Array{T,M}(undef, size(g.taps)..., g.in_per_group, NNlib.channels_out(cdims))
    q = Quire(T)
    for co in axes(Δw, M), ci in 1:(g.in_per_group), k in g.taps
        offset = group_offset(g, co)
        clear!(q)
        for n in axes(x, M), o in g.output
            i = input_index(g, o, k)
            i in g.input || continue  # padding
            fma_product!(q, Δy[o, co, n], x[i, offset + ci, n])
        end
        Δw[weight_tap(g, k), ci, co] = T(q)
    end
    return Δw
end

# Gradient for `b`: the sum of `Δy` over every dimension except the channel dimension.
function ∇quire_conv_bias(Δy::AbstractArray{T,M}) where {T<:Posit,M}
    Δb = Vector{T}(undef, size(Δy, M - 1))
    spatial = CartesianIndices(size(Δy)[1:(M - 2)])
    q = Quire(T)
    for co in eachindex(Δb)
        clear!(q)
        for n in axes(Δy, M), o in spatial
            fma_product!(q, Δy[o, co, n], one(T))
        end
        Δb[co] = T(q)
    end
    return Δb
end

function ChainRulesCore.rrule(
    ::typeof(quire_conv), x::AbstractArray{T,M}, w::AbstractArray{T,M}, cdims::DenseConvDims, b
) where {T<:Posit,M}
    y = quire_conv(x, w, cdims, b)
    project_x, project_w = ProjectTo(x), ProjectTo(w)
    function quire_conv_pullback(Δ)
        Δy = to_posit(T, unthunk(Δ))
        Δx = @thunk project_x(∇quire_conv_data(Δy, w, cdims))
        Δw = @thunk project_w(∇quire_conv_filter(x, Δy, cdims))
        Δb = b === nothing ? NoTangent() : @thunk ∇quire_conv_bias(Δy)
        return NoTangent(), Δx, Δw, NoTangent(), Δb
    end
    return y, quire_conv_pullback
end

# ----------------------------------------------------------------------------------------
# Mean pooling
#
# The mean of a window is accumulated exactly in a quire as the sum of its entries times
# `1 / n` (see `reciprocal`), where `n` is its number of entries, and rounded once. The
# windows are laid out by NNlib's `PoolDims`, so stride, (asymmetric)
# padding and dilation mean exactly what they mean for `NNlib.meanpool` and Lux's
# `MeanPool`, and the index arithmetic is that of the convolution above. As in
# `NNlib.meanpool`, taps that land in the padding read an implicit zero but still count
# towards `n`.
#
# The gradient of an input entry sums the cotangents of the windows it lies in, divided by
# `n`. When it lies in several (overlapping windows), that is a quire accumulation with `r`,
# as in the forward pass. When it lies in only one (windows that tile the input, global
# pooling), there is no sum: it is the cotangent of that window divided by `T(n)`, one posit
# division that rounds the exact quotient once, where a product with `r` would also carry the
# rounding of `r`. This is the rule of `quire_mean`'s gradient below.

# The window geometry of a pooling: a convolution geometry with one channel per group and no
# kernel to mirror.
function ConvGeometry(pdims::PoolDims{N}) where {N}
    padding = NNlib.padding(pdims)
    return ConvGeometry{N}(
        CartesianIndices(NNlib.input_size(pdims)),
        CartesianIndices(NNlib.output_size(pdims)),
        CartesianIndices(NNlib.kernel_size(pdims)),
        NNlib.stride(pdims),
        NNlib.dilation(pdims),
        ntuple(d -> padding[2d - 1], N),
        false,
        1,
        1,
    )
end

function check_pool_sizes(a, spatial::Dims, pdims::PoolDims, name)
    M = ndims(a)
    size(a)[1:(M - 2)] == spatial && size(a, M - 1) == NNlib.channels_in(pdims) ||
        throw(DimensionMismatch("quire_meanpool: $name has size $(size(a)), which does not match $pdims"))
    return nothing
end

"""
    quire_meanpool(x, pdims::PoolDims)

Compute `NNlib.meanpool(x, pdims)` for a posit array `x`, with the mean of every window
accumulated exactly in a quire and rounded once.

`x` has size `(spatial..., channels, batch)`, as for `NNlib.meanpool`, with any number of
spatial dimensions. The result has size `(NNlib.output_size(pdims)..., channels, batch)`.

Each output element is the mean of the `n` entries of its window: every entry is multiplied
by the posit reciprocal `r = 1 / T(n)` inside the quire, and the exact sum of these products
is rounded once. Entries of the window that lie in the padding are zero and count towards
`n`.

`r` is computed in posit arithmetic, so the output is the exact mean only when `r` is exactly
`1 / n` (`n` a power of two, for example). Otherwise it is the exact sum times `r`, rounded
once. In 8-bit posits `r` can be far from `1 / n`: at `Posit{8,2}`, `r * n` is 0.98 for a
`3 × 3` window and 0.96 for `7 × 7`.

Differentiable via ChainRulesCore. An entry of `x` that lies in one window only, as every
entry does when the windows tile the input, gets the cotangent of that window divided by
`T(n)`: one posit division, the exact quotient rounded once. An entry that lies in several
overlapping windows gets the exact sum of their cotangents, each times `r`, accumulated in a
quire and rounded once, as in the forward pass. An entry in no window (a stride larger than
the window) gets zero.
"""
function quire_meanpool(x::AbstractArray{T,M}, pdims::PoolDims) where {T<:Posit,M}
    check_pool_sizes(x, NNlib.input_size(pdims), pdims, "x")
    g = ConvGeometry(pdims)
    r = reciprocal(T, length(g.taps))
    y = Array{T,M}(undef, size(g.output)..., size(x, M - 1), size(x, M))
    q = Quire(T)
    for n in axes(x, M), c in axes(x, M - 1), o in g.output
        clear!(q)
        for k in g.taps
            i = input_index(g, o, k)
            i in g.input || continue  # padding
            fma_product!(q, x[i, c, n], r)
        end
        y[o, c, n] = T(q)  # the only rounding step
    end
    return y
end

# The windows that can contain input position `i`. In each dimension, `i` lies under tap `k`
# of window `o` when
#
#     (o - 1) * stride + (k - 1) * dilation = t,   with  t = i - 1 + pad_lo,
#
# so `k = (t - (o - 1) * stride) / dilation + 1`. Requiring `1 <= k <= K` bounds `o` to
# `cld(t - (K - 1) * dilation, stride) + 1 <= o <= fld(t, stride) + 1`, intersected with the
# output positions. Every window in the range spans `i`; with dilation, `i` can still fall
# between two of its taps (see `on_tap`).
@inline function windows_spanning(g::ConvGeometry, i::CartesianIndex)
    return CartesianIndices(
        map(window_range, Tuple(i), g.stride, g.dilation, g.pad_lo, size(g.taps),
            size(g.output)),
    )
end

# The range above in one dimension, for stride `s`, dilation `d`, padding `p`, window size
# `K` and output size `O`.
@inline function window_range(i, s, d, p, K, O)
    t = i - 1 + p
    return max(1, cld(t - (K - 1) * d, s) + 1):min(O, fld(t, s) + 1)
end

# Whether input position `i` lies under a tap of window `o`, i.e. `k` above is an integer in
# every dimension. Always true without dilation.
@inline function on_tap(g::ConvGeometry, i::CartesianIndex, o::CartesianIndex)
    return all(
        map((i, o, s, d, p) -> (i - 1 + p - (o - 1) * s) % d == 0,
            Tuple(i), Tuple(o), g.stride, g.dilation, g.pad_lo),
    )
end

# The windows that contain input position `i`: those from `windows_spanning` that have a tap
# on it.
@inline function windows_containing(g::ConvGeometry, i::CartesianIndex)
    return Iterators.filter(o -> on_tap(g, i, o), windows_spanning(g, i))
end

# Gradient for `x`: each input entry gathers the output entries whose window contains it.
# An entry in one window gets that window's quotient `Δy / T(n)`, computed once per window.
# An entry in several gets `round(Σ Δy * r)` in the quire, as in the forward pass. Only the
# windows from `windows_spanning` are visited, so the work per entry is the number of windows
# that overlap it, not the window size.
function ∇quire_meanpool(Δy::AbstractArray{T,M}, pdims::PoolDims) where {T<:Posit,M}
    check_pool_sizes(Δy, NNlib.output_size(pdims), pdims, "Δy")
    g = ConvGeometry(pdims)
    window_length = T(length(g.taps))
    r = reciprocal(T, length(g.taps))
    quotients = Δy ./ window_length  # one division per window, rounded once
    Δx = Array{T,M}(undef, size(g.input)..., size(Δy, M - 1), size(Δy, M))
    q = Quire(T)
    for n in axes(Δx, M), c in axes(Δx, M - 1), i in g.input
        windows = windows_containing(g, i)
        first_window = iterate(windows)
        if first_window === nothing  # in no window: the stride skips it
            Δx[i, c, n] = zero(T)
        elseif iterate(windows, last(first_window)) === nothing  # in one window
            Δx[i, c, n] = quotients[first(first_window), c, n]
        else
            clear!(q)
            for o in windows
                fma_product!(q, Δy[o, c, n], r)
            end
            Δx[i, c, n] = T(q)  # the only rounding step
        end
    end
    return Δx
end

function ChainRulesCore.rrule(
    ::typeof(quire_meanpool), x::AbstractArray{T,M}, pdims::PoolDims
) where {T<:Posit,M}
    y = quire_meanpool(x, pdims)
    project_x = ProjectTo(x)
    function quire_meanpool_pullback(Δ)
        Δy = to_posit(T, unthunk(Δ))
        Δx = @thunk project_x(∇quire_meanpool(Δy, pdims))
        return NoTangent(), Δx, NoTangent()
    end
    return y, quire_meanpool_pullback
end

# ----------------------------------------------------------------------------------------
# Mean over dimensions
#
# `Statistics.mean(x; dims)`. The entries of `x` that share every index outside the reduced
# dimensions `R` form a group of `n` entries, and each group is replaced by its mean. As for
# mean pooling, the mean is accumulated in the quire with the posit reciprocal `r = 1 / T(n)`,
#
#     y  = round(Σ x * r)                  the mean of a group
#     Δx = Δy / T(n)                       the gradient for each of its entries
#
# The gradient has no sum to accumulate, so it needs no reciprocal: it is one posit division,
# which rounds the exact quotient once, where `Δy * r` would also carry the rounding of `r`.
# It is the same for every entry of a group, so it is computed once per group.

# The reduced dimensions for `dims`, as `Statistics.mean` reads it: every dimension for `:`,
# otherwise the given ones, where those beyond `ndims(x)` have size 1 and change nothing.
function mean_dims(::AbstractArray{<:Any,N}, dims) where {N}
    dims isa Colon && return ntuple(identity, N)
    all(d -> d isa Integer && d >= 1, dims) ||
        throw(ArgumentError("quire_mean: dims=$dims must be `:` or positive integers"))
    return Tuple(Int.(unique(dims)))
end

# Size of the mean over `R` of an array of size `x_size`: size 1 along `R`.
mean_size(x_size::Dims{N}, R) where {N} = ntuple(d -> d in R ? 1 : x_size[d], N)

# Number of entries in each group: the product of the sizes along `R`.
group_length(x_size::Dims{N}, R) where {N} = prod(d -> d in R ? x_size[d] : 1, 1:N; init=1)

"""
    quire_mean(x; dims=:)

Compute `Statistics.mean(x; dims)` for a posit array `x`, with every mean accumulated
exactly in a quire and rounded once.

`dims` is `:` (the default), a positive integer or a collection of them, as for
`Statistics.mean`. The entries of `x` that share every index outside `dims` form a group of
`n` entries, where `n` is the product of `size(x, d)` over `dims`. Dimensions beyond
`ndims(x)` have size 1. With `dims=:` the result is the mean of all entries, as a posit
scalar. Otherwise it is an array with the size of `x`, except size 1 along `dims`.

Each entry is multiplied by the posit reciprocal `r = 1 / T(n)` inside the quire, and the
exact sum of these products is rounded once, as in [`quire_meanpool`](@ref). The result is
the mean rounded once when `r` is exactly `1 / n` (`n` a power of two). Otherwise it is the
exact sum times `r`, rounded once. In 8-bit posits `T(n)` can be far from `n`. For the 257
tokens of a vision transformer on 256 × 256 images with 16 × 16 patches, `r * n` is 1.004
at `Posit{8,2}`. `Posit{8,0}` saturates at 64, so there `r * n` is 4.02. As with
`Statistics.mean`, a group with no entries (`n = 0`) has mean NaR (0 / 0).

`Statistics.mean` run in posits instead rounds after every addition of the sum, then divides
it by `T(n)`.

Differentiable via ChainRulesCore: the gradient for each entry of `x` is the cotangent of
its group divided by `T(n)`, one posit division rounded once. Only the forward pass needs
`r`, to divide inside the quire. The gradient has no sum, so it is the exact quotient rounded
once.
"""
function quire_mean(x::AbstractArray{T}; dims=:) where {T<:Posit}
    y = quire_mean_keepdims(x, mean_dims(x, dims))
    return dims isa Colon ? only(y) : y
end

# The mean over `R` with size 1 along `R`, for any `dims`.
function quire_mean_keepdims(x::AbstractArray{T,N}, R) where {T<:Posit,N}
    y = Array{T,N}(undef, mean_size(size(x), R))
    members = CartesianIndices(ntuple(d -> d in R ? size(x, d) : 1, N))
    n = length(members)
    n == 0 && return fill!(y, T(NaN))  # 0 / 0, as `Statistics.mean` gives
    r = reciprocal(T, n)
    I1 = oneunit(CartesianIndex{N})
    q = Quire(T)
    for g in CartesianIndices(y)
        clear!(q)
        for m in members
            fma_product!(q, x[g + m - I1], r)
        end
        y[g] = T(q)  # the only rounding step
    end
    return y
end

# Gradient for `x`, of size `x_size`, from the cotangent `Δy` of the mean over `R`.
function ∇quire_mean(Δy::AbstractArray{T,N}, x_size::Dims{N}, R) where {T<:Posit,N}
    size(Δy) == mean_size(x_size, R) ||
        throw(DimensionMismatch("quire_mean: Δy has size $(size(Δy)), expected $(mean_size(x_size, R))"))
    n = T(group_length(x_size, R))
    Δg = Δy ./ n  # one division per group, rounded once
    Δx = Array{T,N}(undef, x_size)
    Δx .= Δg  # copied to every entry of the group
    return Δx
end

function ChainRulesCore.rrule(
    ::typeof(quire_mean), x::AbstractArray{T,N}; dims=:
) where {T<:Posit,N}
    R = mean_dims(x, dims)
    y = quire_mean_keepdims(x, R)
    project_x = ProjectTo(x)
    function quire_mean_pullback(Δ)
        Δ = unthunk(Δ)
        Δy = dims isa Colon ? fill(T(Δ), size(y)) : to_posit(T, Δ)
        Δx = @thunk project_x(∇quire_mean(Δy, size(x), R))
        return NoTangent(), Δx
    end
    return (dims isa Colon ? only(y) : y), quire_mean_pullback
end

# ----------------------------------------------------------------------------------------
# Broadcasting
#
# `a .+ b`, and an array broadcast to a larger size (`a .* ones(T, sz)`). Neither forward pass
# needs a quire: one posit addition already rounds the exact sum once, and a copy doesn't
# round at all. The pullbacks do. An argument broadcast along some dimensions (a positional
# embedding added to every sample of a batch, or a class token copied into each) gets the
# cotangent summed over them, and each entry of that sum is one quire accumulation, rounded
# once.

# `Δ` summed down to size `sz`, the size of an argument broadcast up to `size(Δ)`: over every
# dimension where `sz` is 1 and `Δ` is not, and over the dimensions of `Δ` beyond
# `length(sz)`. Each entry is one quire accumulation, rounded once. When no dimension was
# broadcast, `Δ` itself is returned, reshaped to `sz`.
function quire_sum_to_size(Δ::AbstractArray{T,M}, sz::Dims{N}) where {T<:Posit,M,N}
    N <= M && all(d -> sz[d] in (1, size(Δ, d)), 1:N) ||
        throw(DimensionMismatch("quire_sum_to_size: an array of size $sz does not broadcast to size $(size(Δ))"))
    full = ntuple(d -> d <= N ? sz[d] : 1, M)  # `sz` padded to `M` dimensions
    full == size(Δ) && return reshape(Δ, sz)
    Δs = Array{T,N}(undef, sz)
    members = CartesianIndices(ntuple(d -> full[d] == 1 ? size(Δ, d) : 1, M))
    I1 = oneunit(CartesianIndex{M})
    q = Quire(T)
    for i in CartesianIndices(Δs)
        g = CartesianIndex(ntuple(d -> d <= N ? i[d] : 1, M))
        clear!(q)
        for m in members
            fma_product!(q, Δ[g + m - I1], one(T))
        end
        Δs[i] = T(q)  # the only rounding step
    end
    return Δs
end

"""
    quire_add(a, b)

Compute `a .+ b` for posit arrays `a` and `b` with the same element type, broadcasting as
`.+` does. Every output entry is one posit addition, which rounds the exact sum once. A
quire holding both terms rounds to the same posit, so the forward pass is plain posit
arithmetic.

Differentiable via ChainRulesCore, and the quire is in the pullback. An argument broadcast
along some dimensions gets the cotangent summed over them, with every entry of that sum
accumulated exactly in a quire and rounded once. Zygote's pullback for `.+` instead sums in
posit arithmetic, rounding after every addition. An argument with the size of the output gets
the cotangent unchanged.
"""
quire_add(a::AbstractArray{T}, b::AbstractArray{T}) where {T<:Posit} = a .+ b

function ChainRulesCore.rrule(
    ::typeof(quire_add), a::AbstractArray{T}, b::AbstractArray{T}
) where {T<:Posit}
    y = quire_add(a, b)
    project_a, project_b = ProjectTo(a), ProjectTo(b)
    function quire_add_pullback(Δ)
        Δy = to_posit(T, unthunk(Δ))
        Δa = @thunk project_a(quire_sum_to_size(Δy, size(a)))
        Δb = @thunk project_b(quire_sum_to_size(Δy, size(b)))
        return NoTangent(), Δa, Δb
    end
    return y, quire_add_pullback
end

# `a` broadcast to size `sz`: copied along every dimension where it has size 1, exactly as
# `a .* ones(T, sz)` gives it, since multiplying by one doesn't round. The pullback sums the
# cotangent back over those dimensions in the quire (see `quire_sum_to_size`).
function broadcast_to(a::AbstractArray{T}, sz::Dims) where {T<:Posit}
    y = Array{T}(undef, sz)
    y .= a  # throws a DimensionMismatch if `a` does not broadcast to `sz`
    return y
end

function ChainRulesCore.rrule(
    ::typeof(broadcast_to), a::AbstractArray{T}, sz::Dims
) where {T<:Posit}
    project_a = ProjectTo(a)
    function broadcast_to_pullback(Δ)
        Δa = @thunk project_a(quire_sum_to_size(to_posit(T, unthunk(Δ)), size(a)))
        return NoTangent(), Δa, NoTangent()
    end
    return broadcast_to(a, sz), broadcast_to_pullback
end

# ----------------------------------------------------------------------------------------
# Batch normalization
#
# Data of size `(..., channels, batch)` is viewed as an `(L, C, B)` array, as LuxLib does, and
# each channel `c` is normalised over its `n = L * B` entries `x[:, c, :]`. With the posit
# reciprocal `r = 1 / T(n)`, the steps for one channel are
#
#     μ  = round(Σ x * r)                  the batch mean
#     σ² = round(Σ (x - μ)²) * r           the batch variance
#     s² = σ² + ε,   s = sqrt(s²)
#     γ′ = γ / s                           (1 / s without a scale γ)
#     y  = round(γ′ * x - γ′ * μ + β)      every entry
#
# where `round(...)` is one quire accumulation of exact products of posits, rounded once, and
# everything else is posit arithmetic. The square `(x - μ)²` enters the quire expanded, as
# `x * x - x * μ - x * μ + μ * μ`, so no deviation `x - μ` is rounded. A variance is a mean
# of products, and the quire cannot multiply them by `r` term by term: its exact sum is
# rounded and then multiplied by `r`.

# The batch mean and variance of every channel of `x`, of size `(L, C, B)`.
function batchnorm_statistics(x::AbstractArray{T,3}) where {T<:Posit}
    r = reciprocal(T, size(x, 1) * size(x, 3))
    μ = Vector{T}(undef, size(x, 2))
    σ² = similar(μ)
    q = Quire(T)
    for c in axes(x, 2)
        clear!(q)
        for b in axes(x, 3), l in axes(x, 1)
            fma_product!(q, x[l, c, b], r)
        end
        m = T(q)
        clear!(q)
        for b in axes(x, 3), l in axes(x, 1)
            xi = x[l, c, b]
            fma_product!(q, xi, xi)
            fma_product!(q, xi, -m)
            fma_product!(q, xi, -m)
            fma_product!(q, m, m)
        end
        μ[c] = m
        σ²[c] = T(q) * r
    end
    return μ, σ²
end

# Per channel: `s² = σ² + ε`, `s = sqrt(s²)` and the factor `γ′ = γ / s` that multiplies
# `x - μ`, in posit arithmetic as in LuxLib.
function batchnorm_scales(σ²::AbstractVector{T}, γ, ε::T) where {T<:Posit}
    s² = σ² .+ ε
    s = sqrt.(s²)
    γ′ = γ === nothing ? one(T) ./ s : γ ./ s
    return s², s, γ′
end

# `y = γ′ * (x - μ) + β` for every entry, each one quire accumulation rounded once.
function batchnorm_normalize(
    x::AbstractArray{T,3}, μ::AbstractVector{T}, γ′::AbstractVector{T}, β
) where {T<:Posit}
    y = Array{T,3}(undef, size(x))
    q = Quire(T)
    for b in axes(x, 3), c in axes(x, 2)
        minus_μ = -μ[c]
        for l in axes(x, 1)
            clear!(q)
            fma_product!(q, γ′[c], x[l, c, b])
            fma_product!(q, γ′[c], minus_μ)
            β === nothing || fma_product!(q, β[c], one(T))
            y[l, c, b] = T(q)  # the only rounding step
        end
    end
    return y
end

# Gradients of `y = γ′ * (x - μ) + β` for the cotangent `Δy`. Per channel,
#
#     Δβ = round(Σ Δy)
#     G  = round(Σ Δy * (x - μ)),   Δγ = G / s
#
# If `μ` and `σ²` are the batch statistics, they depend on `x`, and
# `Δx = γ′ * (Δy - mean(Δy) - (x - μ) * mean(Δy * (x - μ)) / s²)`, computed as
#
#     a  = round(Σ Δy * r)                  mean(Δy), with the reciprocal in the quire
#     k  = γ′ * (G * r) / s²                mean(Δy * (x - μ)) is a mean of products
#     Δx = round(γ′ * Δy - γ′ * a - k * x + k * μ)
#
# Otherwise (given statistics) `Δx = round(γ′ * Δy)`. Returns `Δx`, then `Δγ` and `Δβ`, or
# `nothing` for those not asked for.
function ∇batchnorm(
    Δy::AbstractArray{T,3},
    x::AbstractArray{T,3},
    μ::AbstractVector{T},
    s²::AbstractVector{T},
    s::AbstractVector{T},
    γ′::AbstractVector{T},
    want_γ::Bool,
    want_β::Bool,
    batch_stats::Bool,
) where {T<:Posit}
    r = reciprocal(T, size(x, 1) * size(x, 3))
    Δx = Array{T,3}(undef, size(x))
    Δγ = want_γ ? similar(μ) : nothing
    Δβ = want_β ? similar(μ) : nothing
    q, q_sum, q_mean, q_G = Quire(T), Quire(T), Quire(T), Quire(T)
    for c in axes(x, 2)
        minus_μ = -μ[c]
        clear!(q_sum)
        clear!(q_mean)
        clear!(q_G)
        for b in axes(x, 3), l in axes(x, 1)
            d = Δy[l, c, b]
            want_β && fma_product!(q_sum, d, one(T))
            batch_stats && fma_product!(q_mean, d, r)
            if want_γ || batch_stats
                fma_product!(q_G, d, x[l, c, b])
                fma_product!(q_G, d, minus_μ)
            end
        end
        G = T(q_G)
        want_γ && (Δγ[c] = G / s[c])
        want_β && (Δβ[c] = T(q_sum))
        if batch_stats
            minus_a = -T(q_mean)
            k = γ′[c] * (G * r) / s²[c]
            for b in axes(x, 3), l in axes(x, 1)
                clear!(q)
                fma_product!(q, γ′[c], Δy[l, c, b])
                fma_product!(q, γ′[c], minus_a)
                fma_product!(q, -k, x[l, c, b])
                fma_product!(q, k, μ[c])
                Δx[l, c, b] = T(q)
            end
        else
            for b in axes(x, 3), l in axes(x, 1)
                clear!(q)
                fma_product!(q, γ′[c], Δy[l, c, b])
                Δx[l, c, b] = T(q)
            end
        end
    end
    return Δx, Δγ, Δβ
end

# Normalisation with the batch statistics of `x`, of size `(L, C, B)`. Returns `y` and the
# statistics, which feed only the running statistics and get no gradient.
function batchnorm_batch(x::AbstractArray{T,3}, γ, β, epsilon) where {T<:Posit}
    μ, σ² = batchnorm_statistics(x)
    _, _, γ′ = batchnorm_scales(σ², γ, T(epsilon))
    return batchnorm_normalize(x, μ, γ′, β), μ, σ²
end

# Normalisation with given statistics `μ` and `σ²`, which are constants for the gradient.
function batchnorm_given(x::AbstractArray{T,3}, γ, β, μ, σ², epsilon) where {T<:Posit}
    _, _, γ′ = batchnorm_scales(σ², γ, T(epsilon))
    return batchnorm_normalize(x, μ, γ′, β)
end

function ChainRulesCore.rrule(
    ::typeof(batchnorm_batch), x::AbstractArray{T,3}, γ, β, epsilon
) where {T<:Posit}
    μ, σ² = batchnorm_statistics(x)
    s², s, γ′ = batchnorm_scales(σ², γ, T(epsilon))
    y = batchnorm_normalize(x, μ, γ′, β)
    project_x = ProjectTo(x)
    function batchnorm_batch_pullback(Δ)
        Δ = unthunk(Δ)
        Δy = Δ isa AbstractZero ? Δ : unthunk(first(Δ))
        Δy isa AbstractZero &&
            return NoTangent(), ZeroTangent(), ZeroTangent(), ZeroTangent(), NoTangent()
        Δx, Δγ, Δβ = ∇batchnorm(
            to_posit(T, Δy), x, μ, s², s, γ′, γ !== nothing, β !== nothing, true
        )
        return NoTangent(), project_x(Δx), something(Δγ, NoTangent()),
            something(Δβ, NoTangent()), NoTangent()
    end
    return (y, μ, σ²), batchnorm_batch_pullback
end

function ChainRulesCore.rrule(
    ::typeof(batchnorm_given), x::AbstractArray{T,3}, γ, β, μ, σ², epsilon
) where {T<:Posit}
    s², s, γ′ = batchnorm_scales(σ², γ, T(epsilon))
    y = batchnorm_normalize(x, μ, γ′, β)
    project_x = ProjectTo(x)
    function batchnorm_given_pullback(Δ)
        Δy = unthunk(Δ)
        Δy isa AbstractZero && return NoTangent(), ZeroTangent(), ZeroTangent(), ZeroTangent(),
            NoTangent(), NoTangent(), NoTangent()
        Δx, Δγ, Δβ = ∇batchnorm(
            to_posit(T, Δy), x, μ, s², s, γ′, γ !== nothing, β !== nothing, false
        )
        return NoTangent(), project_x(Δx), something(Δγ, NoTangent()),
            something(Δβ, NoTangent()), NoTangent(), NoTangent(), NoTangent()
    end
    return y, batchnorm_given_pullback
end

# The running statistics after a training step, updated as in LuxLib but in posit arithmetic:
# with `m₁ = momentum`, `m₃ = 1 - m₁` and `m₂ = m₁ * n / (n - 1)` (the variance correction),
#
#     running_mean = m₃ * running_mean + m₁ * μ
#     running_var  = m₃ * running_var  + m₂ * σ²
#
# each entry a two-term quire accumulation, rounded once.
function batchnorm_running_statistics(
    rμ::AbstractVector{T}, rσ²::AbstractVector{T}, μ, σ², momentum, n::Integer
) where {T<:Posit}
    m₁ = T(momentum)
    m₃ = one(T) - m₁
    m = T(n)
    m₂ = m₁ * m / (m - one(T))
    q = Quire(T)
    function combine(running, batch, weight)
        clear!(q)
        fma_product!(q, m₃, running)
        fma_product!(q, weight, batch)
        return T(q)
    end
    return map((a, b) -> combine(a, b, m₁), rμ, μ), map((a, b) -> combine(a, b, m₂), rσ², σ²)
end

ChainRulesCore.@non_differentiable batchnorm_running_statistics(::Any...)

is_training(training::Bool) = training
is_training(::Val{training}) where {training} = training::Bool
is_training(training::StaticBool) = dynamic(training)

function check_batchnorm_sizes(x, vectors...)
    N = ndims(x)
    N >= 2 ||
        throw(DimensionMismatch("quire_batchnorm: x needs at least 2 dimensions, got size $(size(x))"))
    for v in vectors
        v === nothing || length(v) == size(x, N - 1) ||
            throw(DimensionMismatch("quire_batchnorm: x has $(size(x, N - 1)) channels (size $(size(x))), but a parameter or statistic has length $(length(v))"))
    end
    return nothing
end

ChainRulesCore.@non_differentiable check_batchnorm_sizes(::Any...)

"""
    quire_batchnorm(x, scale, bias, running_mean, running_var, training, momentum=0.1f0,
                    epsilon=1f-5)

Batch normalization of the posit array `x`, as LuxLib's `batchnorm(x, scale, bias,
running_mean, running_var, training, identity, momentum, epsilon)`, with every sum
accumulated exactly in a quire. Returns the normalised array, of the size of `x`, and the
running statistics `(; running_mean, running_var)` after this call.

`x` has size `(..., channels, batch)`, with at least two dimensions. `scale`, `bias`,
`running_mean` and `running_var` are vectors with one entry per channel and the element type
of `x`, or `nothing`. `training` is `true` or `false`, `Val(true)` or `Val(false)`, or
`True()` or `False()`. `momentum` and `epsilon` are rounded to the element type of `x`.

Each channel is normalised over its `n` entries (every position and the whole batch). In
training, or without running statistics, its own mean `μ` and variance `σ²` are used. With
`T` the posit type and `r = 1 / T(n)` computed in posit arithmetic, they are

    μ  = round(Σ x * r)
    σ² = round(Σ (x - μ)²) * r
    y  = round(γ′ * x - γ′ * μ + bias),  with  γ′ = scale / sqrt(σ² + epsilon)

(`γ′ = 1 / sqrt(σ² + epsilon)` without `scale`). Each `round(...)` is the exact sum of
products of posits accumulated in a quire and rounded once. The square `(x - μ)²` enters the
quire expanded into such products, so no deviation `x - μ` is rounded. Everything else,
including `σ² + epsilon`, the square root and the division, is posit arithmetic.

The mean multiplies every entry by `r` inside the quire. The variance cannot: it is a mean of
products, and the quire only accumulates products of two posits. Its exact sum is rounded,
then multiplied by `r`. It is the mean squared deviation from the posit `μ`, which exceeds
the variance about the exact mean by the square of the error of `μ`.

In test mode with running statistics, `μ = running_mean` and `σ² = running_var`. In
training with running statistics, they are updated as in LuxLib, in posit arithmetic: with
`m₁ = momentum`, `m₃ = 1 - m₁` and `m₂ = m₁ * T(n) / (T(n) - 1)`,

    running_mean = round(m₃ * running_mean + m₁ * μ)
    running_var  = round(m₃ * running_var + m₂ * σ²)

Otherwise the running statistics are returned unchanged.

`n` is often far larger than in pooling, and `r` is computed from `T(n)`. In 8-bit posits
`T(n)` is coarse: at `Posit{8,2}`, `n = 100352` (a batch of 128 at `28 × 28`) becomes 65536,
which makes `μ` and `σ²` about 1.5 times too large, and `Posit{8,0}` saturates at `n = 64`.

Differentiable via ChainRulesCore with respect to `x`, `scale` and `bias`; the statistics are
constants for the gradient, as in LuxLib. Per channel, with `s = sqrt(σ² + epsilon)`:

    Δbias  = round(Σ Δy)
    Δscale = G / s,  with  G = round(Σ Δy * (x - μ))

With the batch statistics, `μ` and `σ²` depend on `x`, and

    Δx = round(γ′ * Δy - γ′ * a - k * x + k * μ)

with `a = round(Σ Δy * r)` (the mean of `Δy`) and `k = γ′ * (G * r) / s²`. With running
statistics, `Δx = round(γ′ * Δy)`. So every gradient entry is one quire accumulation,
rounded once, of the posit factors computed per channel.
"""
function quire_batchnorm(
    x::AbstractArray{T,N},
    scale::Union{Nothing,AbstractVector{T}},
    bias::Union{Nothing,AbstractVector{T}},
    running_mean::Union{Nothing,AbstractVector{T}},
    running_var::Union{Nothing,AbstractVector{T}},
    training,
    momentum=0.1f0,
    epsilon=1.0f-5,
) where {T<:Posit,N}
    check_batchnorm_sizes(x, scale, bias, running_mean, running_var)
    (running_mean === nothing) == (running_var === nothing) ||
        throw(ArgumentError("quire_batchnorm: give both running_mean and running_var, or neither"))
    train = is_training(training)
    x3 = reshape(x, :, size(x, N - 1), size(x, N))
    if train || running_mean === nothing
        y3, μ, σ² = batchnorm_batch(x3, scale, bias, epsilon)
        if train && running_mean !== nothing
            n = size(x3, 1) * size(x3, 3)
            running_mean, running_var = batchnorm_running_statistics(
                running_mean, running_var, μ, σ², momentum, n
            )
        end
    else
        y3 = batchnorm_given(x3, scale, bias, running_mean, running_var, epsilon)
    end
    return reshape(y3, size(x)), (; running_mean, running_var)
end

# ----------------------------------------------------------------------------------------
# Layer normalization
#
# The entries of `x` fall into groups: the entries of one group share every index outside the
# reduced dimensions `R` (LuxLib's `dims`), and each group is normalised over its `n` entries.
# The steps are those of the batch normalization above, per group instead of per channel. With
# the posit reciprocal `r = 1 / T(n)`,
#
#     μ  = round(Σ x * r)                  the mean of the group
#     σ² = round(Σ (x - μ)²) * r           its variance
#     s² = σ² + ε,   s = sqrt(s²)
#     γ′ = γ / s                           (1 / s without a scale γ)
#     y  = round(γ′ * x - γ′ * μ + β)      every entry
#
# Unlike batch normalization, `γ` and `β` don't follow the groups. They broadcast against `x`
# and usually vary along the reduced dimensions (one scale per feature, groups of tokens). So
# `γ′` is the broadcast `γ ./ s`, as in LuxLib: one posit division for every pair of a scale
# entry and a group.
#
# Arrays that broadcast against `x` (statistics, `γ`, `β`, `γ′`) are given all `N` dimensions
# of `x`, with size 1 where they don't vary. Entry `i` of `x` then reads entry
# `pick(varies(A), i)` of such an array `A`, and the entries of `x` that read entry `e` of `A`
# are `e + m - 1` for the offsets `m` in `spread(A, x)`.

# `A` reshaped to `N` dimensions, padding its size with trailing ones.
pad_dims(::Nothing, _) = nothing
pad_dims(A::AbstractArray, N) = reshape(A, ntuple(d -> size(A, d), N))

# Whether `A` varies along each of the `N` dimensions.
varies(A::AbstractArray, N) = ntuple(d -> size(A, d) != 1, N)

# The entry of an array that varies along dimensions `keep` read by entry `i` of `x`.
@inline function pick(keep::NTuple{N,Bool}, i::CartesianIndex{N}) where {N}
    return CartesianIndex(map((k, j) -> k ? j : 1, keep, Tuple(i)))
end

# The offsets from an entry of `A` to the entries of `x` that read it.
spread(A::AbstractArray, x::AbstractArray) =
    CartesianIndices(ntuple(d -> size(A, d) == 1 ? size(x, d) : 1, ndims(x)))

# The reduced dimensions as LuxLib chooses them from `dims`: every dimension for `:`, the given
# ones otherwise, and for `nothing` the leading `ndims(x) - ndims(scale)` dimensions.
function layernorm_dims(x::AbstractArray{T,N}, γ, dims) where {T,N}
    if dims === nothing
        γ === nothing &&
            throw(ArgumentError("quire_layernorm: `dims` must be given explicitly if `scale` and `bias` are `nothing`"))
        ndims(γ) < N ||
            throw(DimensionMismatch("quire_layernorm: with dims=nothing, x needs more dimensions than scale, got sizes $(size(x)) and $(size(γ))"))
        return ntuple(identity, N - ndims(γ))
    end
    dims isa Colon && return ntuple(identity, N)
    all(d -> d isa Integer && 1 <= d <= N, dims) ||
        throw(ArgumentError("quire_layernorm: dims=$dims must lie in 1:$N for an input of size $(size(x))"))
    return Tuple(Int.(unique(dims)))
end

function check_layernorm_sizes(x::AbstractArray{T,N}, γ, β, dims) where {T,N}
    (γ === nothing) == (β === nothing) ||
        throw(ArgumentError("quire_layernorm: give both scale and bias, or neither"))
    for (name, p) in (("scale", γ), ("bias", β))
        p === nothing && continue
        dims === nothing || ndims(p) == N ||
            throw(DimensionMismatch("quire_layernorm: x has size $(size(x)), so $name needs $N dimensions, got size $(size(p))"))
        ndims(p) <= N && all(d -> size(p, d) in (1, size(x, d)), 1:ndims(p)) ||
            throw(DimensionMismatch("quire_layernorm: $name of size $(size(p)) does not broadcast against x of size $(size(x))"))
    end
    return nothing
end

ChainRulesCore.@non_differentiable layernorm_dims(::Any...)
ChainRulesCore.@non_differentiable check_layernorm_sizes(::Any...)

# The mean and variance of every group of `x`, over the dimensions `R`, as arrays of size 1
# along `R`, and the reciprocal `r` of the group size.
function layernorm_statistics(x::AbstractArray{T,N}, R) where {T<:Posit,N}
    μ = Array{T,N}(undef, ntuple(d -> d in R ? 1 : size(x, d), N))
    σ² = similar(μ)
    members = spread(μ, x)
    r = reciprocal(T, length(members))
    I1 = oneunit(CartesianIndex{N})
    q = Quire(T)
    for g in CartesianIndices(μ)
        clear!(q)
        for m in members
            fma_product!(q, x[g + m - I1], r)
        end
        u = T(q)
        minus_u = -u
        clear!(q)
        for m in members
            xi = x[g + m - I1]
            fma_product!(q, xi, xi)
            fma_product!(q, xi, minus_u)
            fma_product!(q, xi, minus_u)
            fma_product!(q, u, u)
        end
        μ[g] = u
        σ²[g] = T(q) * r
    end
    return μ, σ², r
end

# Per group: `s² = σ² + ε`, `s = sqrt(s²)` and `1 / s`, and the broadcast `γ′ = γ ./ s` (or
# `1 ./ s` without a scale), in posit arithmetic as in LuxLib.
function layernorm_scales(σ²::AbstractArray{T}, γ, ε::T) where {T<:Posit}
    s² = σ² .+ ε
    s = sqrt.(s²)
    inv_s = one(T) ./ s
    γ′ = γ === nothing ? inv_s : γ ./ s
    return s², s, inv_s, γ′
end

# `y = γ′ * (x - μ) + β` for every entry, each one quire accumulation rounded once.
function layernorm_normalize(x::AbstractArray{T,N}, μ, γ′, β) where {T<:Posit,N}
    y = Array{T,N}(undef, size(x))
    minus_μ = -μ
    kμ, kγ = varies(μ, N), varies(γ′, N)
    kβ = β === nothing ? kμ : varies(β, N)
    q = Quire(T)
    for i in CartesianIndices(x)
        c = γ′[pick(kγ, i)]
        clear!(q)
        fma_product!(q, c, x[i])
        fma_product!(q, c, minus_μ[pick(kμ, i)])
        β === nothing || fma_product!(q, β[pick(kβ, i)], one(T))
        y[i] = T(q)  # the only rounding step
    end
    return y
end

# Gradients of `y = γ′ * (x - μ) + β` for the cotangent `Δy`, where `μ` and `σ²` are the
# statistics of `x` and depend on it. With `g = Δy * γ`, the gradient for the normalised
# entries, `Δx = (g - mean(g) - (x - μ) * mean(g * (x - μ)) / s²) / s` in every group. The
# quire only holds products of two posits, and `g * (x - μ)` has three factors, so for it `g`
# is rounded to a posit once per entry (`g = Δy` without a scale, exactly). Per group,
#
#     a  = round(Σ Δy * γ) * r              mean(g) is a mean of products
#     G  = round(Σ g * (x - μ))
#     k  = (1 / s) * (G * r) / s²           and so is mean(g * (x - μ))
#     Δx = round(γ′ * Δy - (1 / s) * a - k * x + k * μ)
#
# A mean of products can't take the reciprocal in the quire, so its exact sum is rounded
# and then multiplied by `r`. Without a scale, `a = round(Σ Δy * r)` is a plain mean of `Δy`,
# with the reciprocal in the quire.
#
# Every entry `e` of `γ` and `β` sums over the entries of `x` it applies to:
#
#     Δβ = round(Σ Δy)
#     Δγ = round(Σ Δy * x̂),  with  x̂ = round((1 / s) * x - (1 / s) * μ)
#
# `Δy * (x - μ) / s` has three factors too, so the normalised entry `x̂` is rounded once.
#
# A `seed` is a cotangent of `x` that arrives from elsewhere: the skip of a residual
# connection (see `QuireSkipConnection`). Its entries go into the quire of `Δx` as
# `seed * 1`:
#
#     Δx = round(seed + γ′ * Δy - (1 / s) * a - k * x + k * μ)
#
# so the full gradient of `x` is rounded once, instead of the rounded `Δx` of the layer norm
# being rounded again when the skip's cotangent is added to it.
#
# Returns `Δx`, then `Δγ` and `Δβ` (`nothing` without a scale and bias).
function ∇layernorm(
    Δy::AbstractArray{T,N}, x::AbstractArray{T,N}, μ, s², inv_s, γ′, γ, β, r::T,
    seed::Union{Nothing,AbstractArray{T,N}}=nothing,
) where {T<:Posit,N}
    Δx = Array{T,N}(undef, size(x))
    I1 = oneunit(CartesianIndex{N})
    kγ′ = varies(γ′, N)
    kγ = γ === nothing ? kγ′ : varies(γ, N)
    members = spread(μ, x)
    q, q_a, q_G = Quire(T), Quire(T), Quire(T)
    for g in CartesianIndices(μ)
        minus_μ = -μ[g]
        clear!(q_a)
        clear!(q_G)
        for m in members
            i = g + m - I1
            if γ === nothing
                d = Δy[i]
                fma_product!(q_a, d, r)
            else
                γi = γ[pick(kγ, i)]
                fma_product!(q_a, Δy[i], γi)  # the exact product
                d = Δy[i] * γi                # rounded once, for G
            end
            fma_product!(q_G, d, x[i])
            fma_product!(q_G, d, minus_μ)
        end
        minus_a = γ === nothing ? -T(q_a) : -(T(q_a) * r)
        k = inv_s[g] * (T(q_G) * r) / s²[g]
        minus_k = -k
        for m in members
            i = g + m - I1
            clear!(q)
            seed === nothing || fma_product!(q, seed[i], one(T))
            fma_product!(q, γ′[pick(kγ′, i)], Δy[i])
            fma_product!(q, inv_s[g], minus_a)
            fma_product!(q, minus_k, x[i])
            fma_product!(q, k, μ[g])
            Δx[i] = T(q)
        end
    end
    γ === nothing && return Δx, nothing, nothing

    kμ = varies(μ, N)
    Δγ = Array{T,N}(undef, size(γ))
    for e in CartesianIndices(γ)
        clear!(q_G)
        for m in spread(γ, x)
            i = e + m - I1
            gi = pick(kμ, i)
            clear!(q)
            fma_product!(q, inv_s[gi], x[i])
            fma_product!(q, inv_s[gi], -μ[gi])
            fma_product!(q_G, Δy[i], T(q))  # x̂, rounded once
        end
        Δγ[e] = T(q_G)
    end
    Δβ = Array{T,N}(undef, size(β))
    for e in CartesianIndices(β)
        clear!(q_a)
        for m in spread(β, x)
            fma_product!(q_a, Δy[e + m - I1], one(T))
        end
        Δβ[e] = T(q_a)
    end
    return Δx, Δγ, Δβ
end

# Layer normalization of `x` over the dimensions `R`, with `γ` and `β` of any size that
# broadcasts against `x` from its leading dimensions.
function layernorm_core(x::AbstractArray{T,N}, γ, β, R, epsilon) where {T<:Posit,N}
    μ, σ², _ = layernorm_statistics(x, R)
    _, _, _, γ′ = layernorm_scales(σ², pad_dims(γ, N), T(epsilon))
    return layernorm_normalize(x, μ, γ′, pad_dims(β, N))
end

# `layernorm_core(x, γ, β, R, epsilon)`, and its pullback `∇(Δy, Δskip)`. The pullback
# takes the cotangent `Δy` of the result and a cotangent `Δskip` of `x` from elsewhere,
# which enters the quire of `Δx` (see `∇layernorm`). Either may be a zero tangent. It
# returns the tangents of `x`, `γ` and `β`.
function layernorm_core_forward(x::AbstractArray{T,N}, γ, β, R, epsilon) where {T<:Posit,N}
    γN, βN = pad_dims(γ, N), pad_dims(β, N)
    μ, σ², r = layernorm_statistics(x, R)
    s², _, inv_s, γ′ = layernorm_scales(σ², γN, T(epsilon))
    y = layernorm_normalize(x, μ, γ′, βN)
    project_x = ProjectTo(x)
    function ∇(Δy, Δskip)
        if Δy isa AbstractZero
            Δx = Δskip isa AbstractZero ? ZeroTangent() : project_x(to_posit(T, Δskip))
            return Δx, ZeroTangent(), ZeroTangent()
        end
        seed = Δskip isa AbstractZero ? nothing : to_posit(T, Δskip)
        Δx, Δγ, Δβ = ∇layernorm(to_posit(T, Δy), x, μ, s², inv_s, γ′, γN, βN, r, seed)
        return project_x(Δx), γ === nothing ? NoTangent() : reshape(Δγ, size(γ)),
            β === nothing ? NoTangent() : reshape(Δβ, size(β))
    end
    return y, ∇
end

function ChainRulesCore.rrule(
    ::typeof(layernorm_core), x::AbstractArray{T,N}, γ, β, R, epsilon
) where {T<:Posit,N}
    y, ∇ = layernorm_core_forward(x, γ, β, R, epsilon)
    function layernorm_core_pullback(Δ)
        return NoTangent(), ∇(unthunk(Δ), ZeroTangent())..., NoTangent(), NoTangent()
    end
    return y, layernorm_core_pullback
end

# `layernorm_core` and `x` itself, which a residual connection passes on as its skip. The
# cotangents of both outputs reach `x`. The pullback adds them in the quire of `Δx`, which
# is then rounded once.
layernorm_core_and_skip(x, γ, β, R, epsilon) = (layernorm_core(x, γ, β, R, epsilon), x)

function ChainRulesCore.rrule(
    ::typeof(layernorm_core_and_skip), x::AbstractArray{T,N}, γ, β, R, epsilon
) where {T<:Posit,N}
    y, ∇ = layernorm_core_forward(x, γ, β, R, epsilon)
    function layernorm_core_and_skip_pullback(Δ)
        Δ = unthunk(Δ)
        Δy, Δskip = Δ isa AbstractZero ? (Δ, Δ) : (unthunk(Δ[1]), unthunk(Δ[2]))
        return NoTangent(), ∇(Δy, Δskip)..., NoTangent(), NoTangent()
    end
    return (y, x), layernorm_core_and_skip_pullback
end

"""
    quire_layernorm(x, scale, bias, dims=1:(ndims(x) - 1), epsilon=1f-5)

Layer normalization of the posit array `x`, as LuxLib's `layernorm(x, scale, bias, identity,
dims, epsilon)`, with every sum accumulated exactly in a quire. Returns the normalised array,
of the size of `x`.

`x` is normalised over the dimensions `dims`. These are an integer, a tuple or range of
integers, or `:` for all of them. If `dims` is `nothing`, they are the leading
`ndims(x) - ndims(scale)` dimensions, as in LuxLib. The entries of `x` that share every index
outside `dims` form a group, and each group is normalised over its own `n` entries. `scale`
and `bias` are both arrays with the element type of `x`, or both `nothing`. Each must
broadcast against `x` without changing its size. Unless `dims` is `nothing`, it must also
have the `ndims(x)` dimensions of `x`. With `dims=nothing` they broadcast from the leading
dimensions of `x`, as in LuxLib. `epsilon` is rounded to the element type of `x`.

With `T` the posit type and `r = 1 / T(n)` computed in posit arithmetic, each group has

    μ  = round(Σ x * r)
    σ² = round(Σ (x - μ)²) * r
    y  = round(γ′ * x - γ′ * μ + bias),  with  γ′ = scale ./ sqrt(σ² + epsilon)

(`γ′ = 1 / sqrt(σ² + epsilon)` without `scale`), where `scale` and `bias` broadcast against
`x` as in LuxLib. Each `round(...)` is the exact sum of products of posits accumulated in a
quire and rounded once. The square `(x - μ)²` enters the quire expanded into such products,
so no deviation `x - μ` is rounded. Everything else is posit arithmetic: `σ² + epsilon`, the
square root, and the division `γ′`, one per pair of a scale entry and a group. As in
[`quire_batchnorm`](@ref), the variance is a mean of products, so its exact sum is rounded and
then multiplied by `r`.

In 8-bit posits `T(n)` can be coarse: `Posit{8,0}` saturates at `n = 64`, so larger groups
come out with `μ` and `σ²` too large.

Differentiable via ChainRulesCore with respect to `x`, `scale` and `bias`. Unlike in
`quire_batchnorm`, the statistics always depend on `x`. Per group, with `s = sqrt(σ² +
epsilon)` and `g = Δy * scale` (`g = Δy` without a scale):

    Δx = round(γ′ * Δy - (1 / s) * a - k * x + k * μ)

with `a = round(Σ Δy * scale) * r` (the mean of `g`), `G = round(Σ g * (x - μ))` and
`k = (1 / s) * (G * r) / s²`. The means of `g` and of `g * (x - μ)` are means of products,
so as for the variance, the exact sum is rounded and then multiplied by `r`. Without a
scale, `a = round(Σ Δy * r)`, the mean of `Δy`, with `r` in the quire. Every entry of
`scale` and `bias` sums over the entries of `x` it applies to:

    Δbias  = round(Σ Δy)
    Δscale = round(Σ Δy * x̂),  with  x̂ = round((1 / s) * x - (1 / s) * μ)

The quire only accumulates products of two posits. `g * (x - μ)` and `Δy * (x - μ) / s` have
three factors, so one of them is rounded first: in these, `g` and `x̂` are rounded once per
entry.
Apart from that, every gradient entry is one quire accumulation, rounded once, of posit
factors.
"""
function quire_layernorm(
    x::AbstractArray{T,N},
    scale::Union{Nothing,AbstractArray{T}},
    bias::Union{Nothing,AbstractArray{T}},
    dims=1:(N - 1),
    epsilon=1.0f-5,
) where {T<:Posit,N}
    check_layernorm_sizes(x, scale, bias, dims)
    R = layernorm_dims(x, scale, dims)
    return layernorm_core(x, scale, bias, R, epsilon)
end

# `quire_layernorm(x, scale, bias, dims, epsilon)` and `x`, for `QuireSkipConnection`. The
# cotangent that reaches `x` through the skip goes into the quire of `Δx`.
function layernorm_and_skip(
    x::AbstractArray{T,N},
    scale::Union{Nothing,AbstractArray{T}},
    bias::Union{Nothing,AbstractArray{T}},
    dims,
    epsilon,
) where {T<:Posit,N}
    check_layernorm_sizes(x, scale, bias, dims)
    R = layernorm_dims(x, scale, dims)
    return layernorm_core_and_skip(x, scale, bias, R, epsilon)
end

# ----------------------------------------------------------------------------------------
# Scaled dot-product attention
#
# Queries, keys and values have sizes `(dh, H, Lq, B)`, `(dh, H, Lk, B)` and `(dv, H, Lk, B)`
# (`H` heads, `Lq` queries, `Lk` keys and a batch of `B`), the layout LuxLib uses with
# `head_dim=1` and `token_dim=3`. The attention weights have size `(Lk, Lq, H, B)`. For each
# head, batch entry and query, with the posit scale `c = 1 / sqrt(T(dh))`,
#
#     z[s] = round(Σ k[:, s] * q)          the dot product with key s
#     t[s] = round(c * z[s] - c * z[m])    the logit, shifted by the largest one (m = argmax z)
#     e[s] = exp(t[s])
#     S    = round(Σ e)
#     α[s] = e[s] / S                      the attention weights
#
# and then, after attention dropout turns `α` into `α′`,
#
#     x    = round(Σ v[:, s] * α′[s])      the output, one entry per value feature
#
# where `round(...)` is one quire accumulation of exact products of posits, rounded once, and
# everything else is posit arithmetic. The logit `c * (k ⋅ q)` has three factors, and the
# quire only holds products of two, so the dot product `z` is rounded first, as the variance
# is in the normalizations. The shift by the largest logit (NNlib's softmax subtracts it too,
# so that `exp` can't overflow) is the exact product `c * z[m]` in the same quire. So `t` is
# rounded once, and the largest `t` is exactly 0.
#
# Keys masked out for a query get `α[s] = 0` and are left out of `m` and `S`. (Posit `exp`
# never underflows to 0, so they can't be given a very negative logit instead.) If every key
# is masked out, the weights of that query are NaR, as Lux's are NaN.

# Whether key `s` is visible to query `l` of head `h` and batch entry `b`.
@inline keeps(::Nothing, _, _, _, _) = true
@inline keeps(mask::AbstractArray{Bool,4}, s, l, h, b) = mask[s, l, h, b]

# An array of size `(features, heads, tokens, batch...)` reshaped to one batch dimension.
flatten_batch(a::AbstractArray) = reshape(a, size(a, 1), size(a, 2), size(a, 3), :)

# The scale `1 / sqrt(dh)`, in posit arithmetic as in LuxLib.
attention_scale(::Type{T}, dh::Integer) where {T<:Posit} = one(T) / sqrt(T(dh))

function check_attention_sizes(q::AbstractArray{<:Any,N}, k, v) where {N}
    N >= 4 && ndims(k) == ndims(v) == N ||
        throw(DimensionMismatch("quire_attention: q, k and v need the same number of dimensions, at least 4 (head_dim, heads, tokens, batch...), got sizes $(size(q)), $(size(k)) and $(size(v))"))
    size(q, 1) == size(k, 1) ||
        throw(DimensionMismatch("quire_attention: q and k need the same head_dim (first dimension), got sizes $(size(q)) and $(size(k))"))
    size(q, 2) == size(k, 2) == size(v, 2) ||
        throw(DimensionMismatch("quire_attention: q, k and v need the same number of heads (second dimension), got sizes $(size(q)), $(size(k)) and $(size(v))"))
    size(k, 3) == size(v, 3) ||
        throw(DimensionMismatch("quire_attention: k and v need the same number of tokens (third dimension), got sizes $(size(k)) and $(size(v))"))
    size(q)[4:end] == size(k)[4:end] == size(v)[4:end] ||
        throw(DimensionMismatch("quire_attention: q, k and v need the same batch dimensions (fourth onwards), got sizes $(size(q)), $(size(k)) and $(size(v))"))
    return nothing
end

# The mask as a Bool array of size `(Lk, Lq, H, B)`, or `nothing` if every key is visible.
# `is_causal=true` lets query `l` see keys `1:l`, as LuxLib's `make_causal_mask`.
function attention_mask(q::AbstractArray{<:Any,N}, k, mask, is_causal) where {N}
    if is_causal isa Bool
        mask === nothing ||
            throw(ArgumentError("quire_attention: `mask` and `is_causal` cannot both be specified"))
        is_causal || return nothing
        mask = [s <= l for s in 1:size(k, 3), l in 1:size(q, 3)]
    end
    mask === nothing && return nothing
    shape = (size(k, 3), size(q, 3), size(q, 2), size(q)[4:end]...)
    mask isa AbstractArray{Bool} ||
        throw(ArgumentError("quire_attention: the mask must be a Bool array, got a $(typeof(mask))"))
    ndims(mask) <= N && all(d -> size(mask, d) in (1, shape[d]), 1:ndims(mask)) ||
        throw(DimensionMismatch("quire_attention: a mask of size $(size(mask)) does not broadcast to the attention weights, of size $shape"))
    return flatten_batch(falses(shape) .| mask)
end

ChainRulesCore.@non_differentiable check_attention_sizes(::Any...)
ChainRulesCore.@non_differentiable attention_mask(::Any...)

# The attention weights `α` for `q` and `k`.
function attention_weights(q::AbstractArray{T,4}, k::AbstractArray{T,4}, mask) where {T<:Posit}
    dh, H, Lq, B = size(q)
    Lk = size(k, 3)
    c = attention_scale(T, dh)
    α = Array{T,4}(undef, Lk, Lq, H, B)
    z = Vector{T}(undef, Lk)
    acc, acc_S = Quire(T), Quire(T)
    for b in 1:B, h in 1:H, l in 1:Lq
        m = 0  # the visible key with the largest dot product
        for s in 1:Lk
            keeps(mask, s, l, h, b) || continue
            clear!(acc)
            for d in 1:dh
                fma_product!(acc, k[d, h, s, b], q[d, h, l, b])
            end
            z[s] = T(acc)
            (m == 0 || z[s] > z[m]) && (m = s)
        end
        if m == 0  # every key is masked out
            α[:, l, h, b] .= T(NaN)
            continue
        end
        minus_zm = -z[m]
        clear!(acc_S)
        for s in 1:Lk
            keeps(mask, s, l, h, b) || continue
            clear!(acc)
            fma_product!(acc, c, z[s])
            fma_product!(acc, c, minus_zm)
            e = exp(T(acc))
            α[s, l, h, b] = e
            fma_product!(acc_S, e, one(T))
        end
        S = T(acc_S)
        for s in 1:Lk
            α[s, l, h, b] = keeps(mask, s, l, h, b) ? α[s, l, h, b] / S : zero(T)
        end
    end
    return α
end

# Gradients of the attention weights for the cotangent `Δα`. The softmax gradient is
# `Δt = α * (Δα - w)` with `w = Σ α * Δα`, and the logit `c * (k ⋅ q)` passes `c * Δt` to the
# dot products. Per query,
#
#     w  = round(Σ α * Δα)
#     Δt = round(α * Δα - α * w)               every entry
#     Δq = round(Σ_s Δt[s] * k[:, s]) * c
#     Δk = round(Σ_l Δt[l] * q[:, l]) * c      (summed over the queries instead)
#
# `c * Δt * k` has three factors, so the sum is rounded first and then scaled, as in the forward
# pass. Masked-out keys have `α = 0` and so `Δt = 0`. The shift by the largest logit gets no
# gradient: the softmax doesn't depend on it.
function ∇attention_weights(
    Δα::AbstractArray{T,4}, α::AbstractArray{T,4}, q::AbstractArray{T,4}, k::AbstractArray{T,4}
) where {T<:Posit}
    dh, H, Lq, B = size(q)
    Lk = size(k, 3)
    c = attention_scale(T, dh)
    Δt = similar(α)
    acc = Quire(T)
    for b in 1:B, h in 1:H, l in 1:Lq
        clear!(acc)
        for s in 1:Lk
            fma_product!(acc, α[s, l, h, b], Δα[s, l, h, b])
        end
        minus_w = -T(acc)
        for s in 1:Lk
            a = α[s, l, h, b]
            clear!(acc)
            fma_product!(acc, a, Δα[s, l, h, b])
            fma_product!(acc, a, minus_w)
            Δt[s, l, h, b] = T(acc)
        end
    end
    Δq = Array{T,4}(undef, size(q))
    for b in 1:B, l in 1:Lq, h in 1:H, d in 1:dh
        clear!(acc)
        for s in 1:Lk
            fma_product!(acc, Δt[s, l, h, b], k[d, h, s, b])
        end
        Δq[d, h, l, b] = T(acc) * c
    end
    Δk = Array{T,4}(undef, size(k))
    for b in 1:B, s in 1:Lk, h in 1:H, d in 1:dh
        clear!(acc)
        for l in 1:Lq
            fma_product!(acc, Δt[s, l, h, b], q[d, h, l, b])
        end
        Δk[d, h, s, b] = T(acc) * c
    end
    return Δq, Δk
end

function ChainRulesCore.rrule(
    ::typeof(attention_weights), q::AbstractArray{T,4}, k::AbstractArray{T,4}, mask
) where {T<:Posit}
    α = attention_weights(q, k, mask)
    project_q, project_k = ProjectTo(q), ProjectTo(k)
    function attention_weights_pullback(Δ)
        Δα = unthunk(Δ)
        Δα isa AbstractZero && return NoTangent(), ZeroTangent(), ZeroTangent(), NoTangent()
        Δq, Δk = ∇attention_weights(to_posit(T, Δα), α, q, k)
        return NoTangent(), project_q(Δq), project_k(Δk), NoTangent()
    end
    return α, attention_weights_pullback
end

# The output `x = round(Σ v[:, s] * α[s])` for every head, query and batch entry, of size
# `(dv, H, Lq, B)`.
function attention_values(v::AbstractArray{T,4}, α::AbstractArray{T,4}) where {T<:Posit}
    dv, H, Lk, B = size(v)
    Lq = size(α, 2)
    x = Array{T,4}(undef, dv, H, Lq, B)
    acc = Quire(T)
    for b in 1:B, l in 1:Lq, h in 1:H, e in 1:dv
        clear!(acc)
        for s in 1:Lk
            fma_product!(acc, v[e, h, s, b], α[s, l, h, b])
        end
        x[e, h, l, b] = T(acc)  # the only rounding step
    end
    return x
end

# Gradients of `attention_values`, each entry one quire accumulation rounded once:
# `Δv = round(Σ_l Δx[:, l] * α[s, l])` and `Δα = round(Σ Δx[:, l] * v[:, s])`.
function ∇attention_values(
    Δx::AbstractArray{T,4}, v::AbstractArray{T,4}, α::AbstractArray{T,4}
) where {T<:Posit}
    dv, H, Lk, B = size(v)
    Lq = size(α, 2)
    acc = Quire(T)
    Δv = Array{T,4}(undef, size(v))
    for b in 1:B, s in 1:Lk, h in 1:H, e in 1:dv
        clear!(acc)
        for l in 1:Lq
            fma_product!(acc, Δx[e, h, l, b], α[s, l, h, b])
        end
        Δv[e, h, s, b] = T(acc)
    end
    Δα = Array{T,4}(undef, size(α))
    for b in 1:B, h in 1:H, l in 1:Lq, s in 1:Lk
        clear!(acc)
        for e in 1:dv
            fma_product!(acc, Δx[e, h, l, b], v[e, h, s, b])
        end
        Δα[s, l, h, b] = T(acc)
    end
    return Δv, Δα
end

function ChainRulesCore.rrule(
    ::typeof(attention_values), v::AbstractArray{T,4}, α::AbstractArray{T,4}
) where {T<:Posit}
    x = attention_values(v, α)
    project_v, project_α = ProjectTo(v), ProjectTo(α)
    function attention_values_pullback(Δ)
        Δx = unthunk(Δ)
        Δx isa AbstractZero && return NoTangent(), ZeroTangent(), ZeroTangent()
        Δv, Δα = ∇attention_values(to_posit(T, Δx), v, α)
        return NoTangent(), project_v(Δv), project_α(Δα)
    end
    return x, attention_values_pullback
end

"""
    quire_attention(q, k, v; mask=nothing, is_causal=nothing, fdrop=identity)

Scaled dot-product attention of the posit arrays `q`, `k` and `v`, as LuxLib's
`scaled_dot_product_attention(q, k, v; head_dim=1, token_dim=3, mask, is_causal, fdrop)`, with
every sum accumulated exactly in a quire. Returns the output `x` and the attention weights
`α`, the latter after `fdrop`.

`q`, `k` and `v` have sizes `(dh, H, Lq, batch...)`, `(dh, H, Lk, batch...)` and
`(dv, H, Lk, batch...)`, with at least one batch dimension: per-head features, `H` heads,
`Lq` queries and `Lk` keys. `x` has size `(dv, H, Lq, batch...)` and `α` has size
`(Lk, Lq, H, batch...)`. Unlike LuxLib, `k` and `v` must have all `H` heads (no grouped keys
and values).

`mask` is a Bool array that broadcasts to the size of `α`, with `true` where a query may see
a key. `is_causal=true` lets query `l` see keys `1:l` only, and can't be combined with a mask
(nor can `is_causal=false`, as in LuxLib). `fdrop` is applied to `α` before the values are
weighted, and `α` is returned after it. Lux's `MultiHeadAttention` passes its attention
dropout here.

With `T` the posit type and `c = 1 / sqrt(T(dh))` computed in posit arithmetic, for each head,
batch entry and query, over the keys `s` it can see,

    z[s] = round(Σ k[:, s] * q)
    t[s] = round(c * z[s] - c * z[m]),   with  m = argmax z
    α[s] = exp(t[s]) / S,                with  S = round(Σ exp(t))

and the output is `x = round(Σ v[:, s] * fdrop(α)[s])`. Each `round(...)` is the exact sum of
products of posits accumulated in a quire and rounded once. `exp` and the division are posit
operations. The logit `c * (k ⋅ q)` has three factors, but the quire only accumulates products
of two posits, so the dot product `z` is rounded first. The largest logit is subtracted inside
the same quire, so the shifted logit `t` is rounded once, and its largest value is exactly 0.

Masked-out keys get `α = 0` (posit `exp` never underflows to 0). If a query can see no key,
its weights are NaR, as Lux's are NaN. A NaR key or value doesn't reach the queries whose
weight for it is 0 (masked out, or dropped out by `fdrop`): UniversalNumbers' quire drops a
product with a zero factor, even `NaR * 0`, although `NaR * 0` is NaR in scalar posit
arithmetic. Lux gives NaN there, since `0 * NaN = NaN`.

Differentiable via ChainRulesCore with respect to `q`, `k` and `v`. With `w = round(Σ α * Δα)`
per query and `Δt = round(α * Δα - α * w)` per entry (the gradient of the softmax),

    Δq = round(Σ_s Δt[s] * k[:, s]) * c
    Δk = round(Σ_l Δt[l] * q[:, l]) * c
    Δv = round(Σ_l Δx[:, l] * α′[s, l])
    Δα = round(Σ Δx[:, l] * v[:, s])

where `α′ = fdrop(α)`, and `Δα` then goes back through `fdrop`. `c * Δt * k` has three
factors, so the gradients of `q` and `k` are rounded sums scaled afterwards, as in the forward
pass.
"""
function quire_attention(
    q::AbstractArray{T,N},
    k::AbstractArray{T,N},
    v::AbstractArray{T,N};
    mask=nothing,
    is_causal::Union{Bool,Nothing}=nothing,
    fdrop::F=identity,
) where {T<:Posit,N,F}
    check_attention_sizes(q, k, v)
    batch = size(q)[4:end]
    α = attention_weights(flatten_batch(q), flatten_batch(k), attention_mask(q, k, mask, is_causal))
    α = fdrop(reshape(α, size(α, 1), size(α, 2), size(α, 3), batch...))
    x = attention_values(flatten_batch(v), flatten_batch(α))
    return reshape(x, size(x, 1), size(x, 2), size(x, 3), batch...), α
end
