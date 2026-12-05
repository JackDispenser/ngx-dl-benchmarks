using QuireLayers
using Lux, Optimisers, Random, Test, UniversalNumbers, Zygote
using NNlib: NNlib, DenseConvDims, PoolDims
using Statistics: mean
using ConcreteStructs: @concrete
using LuxCore: LuxCore

const P8 = Posit{8,0,UInt8}
const P16 = Posit{16,1,UInt16}
const P32 = Posit{32,2,UInt32}

# Reference: evaluate A * B .+ c exactly in BigFloat, then round to posit once.
exact(x) = BigFloat.(Float64.(x))
function exact_matmul(A, B, c=zeros(eltype(A), size(A, 1)))
    return eltype(A).(Float64.(exact(A) * exact(B) .+ exact(c)))
end

# The same computation in ordinary posit arithmetic, rounding after every operation.
function naive_matmul(A, B, c)
    Y = similar(A, size(A, 1), size(B, 2))
    for j in axes(B, 2), i in axes(A, 1)
        s = c[i]
        for k in axes(A, 2)
            s += A[i, k] * B[k, j]
        end
        Y[i, j] = s
    end
    return Y
end

randposit(rng, P, dims...) = P.(randn(rng, Float64, dims...) ./ 4)

# Convolution layouts to test QuireConv against Conv: (kernel, channels, keywords, input size).
const CONV_CASES = [
    ((3, 3), 3 => 4, (;), (8, 7, 3, 2)),
    ((3, 3), 4 => 6, (; stride=2, pad=(1, 0, 2, 1), dilation=(1, 2), groups=2,
                       cross_correlation=true), (9, 10, 4, 2)),
    ((4, 3), 2 => 2, (; pad=SamePad()), (6, 5, 2, 1)),
    ((5,), 2 => 3, (; stride=2, pad=1), (20, 2, 2)),                     # 1D
    ((2, 3, 2), 2 => 2, (; pad=1, stride=(1, 2, 1)), (5, 6, 4, 2, 1)),  # 3D
]

# Reference: the equivalent Lux layer evaluated exactly in BigFloat, then rounded to posit.
exact_apply(layer, x, ps, st) = first(layer(exact(x), map(exact, ps), st))
round_to(P, x) = P.(Float64.(x))

# Mean pooling layouts to test QuireMeanPool against MeanPool: (window, keywords, input size).
const POOL_CASES = [
    ((2, 2), (;), (8, 6, 3, 2)),                         # LeNet-5's subsampling
    ((3, 3), (; stride=2, pad=1), (9, 8, 2, 2)),         # overlapping windows
    ((3, 2), (; stride=(1, 2), pad=(1, 0, 2, 1), dilation=(2, 1)), (9, 7, 2, 2)),
    ((4, 3), (; stride=2, pad=SamePad()), (7, 6, 2, 1)),
    ((2, 2), (; pad=(1, 2)), (5, 4, 2, 2)),              # some windows lie entirely in the padding
    ((2, 2), (; stride=3), (8, 7, 2, 2)),                # some entries lie in no window
    ((4,), (; stride=3, pad=1), (20, 2, 2)),                        # 1D
    ((2, 3, 2), (; pad=1, stride=(1, 2, 1)), (5, 6, 4, 2, 1)),     # 3D
]

# The reciprocal of a count `n` as QuireLayers computes it, in posit arithmetic, and its exact
# value.
posit_reciprocal(P, n) = one(P) / P(n)
exact_reciprocal(P, n) = BigFloat(Float64(posit_reciprocal(P, n)))

# What QuireMeanPool should return, given the result `y` of MeanPool run exactly in BigFloat.
# For a window of `n` entries, MeanPool multiplies every window sum by `BigFloat(1 / n)`, so
# dividing `y` by the same factor gives back the exact sum. QuireMeanPool multiplies that sum
# by the posit reciprocal of `n` and rounds once.
function posit_mean(P, window, y)
    n = prod(window)
    return round_to(P, y ./ BigFloat(1 / n) .* exact_reciprocal(P, n))
end

# The number of windows of the Lux pooling layer `lp` that contain each entry of `x`: the
# gradient of `lp` run exactly in BigFloat for a cotangent of ones, times `n`.
function window_counts(lp, x, window)
    nt = NamedTuple()
    g = only(Zygote.gradient(x -> sum(first(lp(x, nt, nt))), exact(x)))
    return round.(Int, g .* prod(window))
end

# What the gradient of a quire mean pooling should be, given the gradient `rx` of the Lux
# pooling run exactly in BigFloat for the same cotangent, and the number of windows `w` that
# contain each entry. In one window, the entry gets the cotangent of that window divided by
# P(n), rounded once. In several, it gets the exact sum of their cotangents times 1 / P(n),
# rounded once, as in the forward pass (and zero in none).
function posit_mean_gradient(P, window, rx, w)
    n = prod(window)
    quotients = round_to(P, rx ./ BigFloat(1 / n) ./ BigFloat(Float64(P(n))))
    return ifelse.(w .== 1, quotients, posit_mean(P, window, rx))
end

# Adaptive mean pooling layouts to test QuireAdaptiveMeanPool against AdaptiveMeanPool:
# (output size, input size, the window chosen for that input).
const ADAPTIVE_CASES = [
    ((4, 3), (8, 6, 3, 2), (2, 2)),             # windows tile the input
    ((3, 3), (7, 9, 2, 2), (3, 3)),             # stride (2, 3): overlapping windows in dim 1
    ((4, 2), (7, 8, 2, 2), (4, 4)),             # stride (1, 4): a power of two, overlapping
    ((1, 1), (5, 6, 3, 2), (5, 6)),             # global mean
    ((5, 4), (5, 4, 2, 1), (1, 1)),             # identity
    ((3,), (10, 2, 2), (4,)),                   # 1D
    ((2, 2, 1), (5, 4, 3, 2, 1), (3, 2, 3)),    # 3D
]

# Inputs to test QuireGlobalMeanPool against GlobalMeanPool, which pools each channel in one
# window of the input's spatial size.
const GLOBAL_CASES = [
    (4, 8, 3, 2),      # n = 32: the mean, rounded once
    (5, 5, 3, 2),      # n = 25
    (7, 7, 2, 2),      # n = 49: Posit{8,0} divides by 64
    (1, 1, 3, 2),      # n = 1: the identity
    (10, 2, 2),        # 1D
    (3, 4, 2, 2, 2),   # 3D: n = 24
]

# Means over dimensions to test quire_mean against Statistics.mean: (input size, dims).
const MEAN_CASES = [
    ((6, 9, 3), 2),          # (embed, tokens, batch), as in the vision transformer
    ((6, 16, 3), 2),         # n = 16: the mean, rounded once
    ((5, 7, 3), 1),
    ((5, 7, 3), (1, 3)),
    ((4, 3, 2, 5), (4, 2)),
    ((5, 7, 3), [3, 1, 3]),  # a vector of dims, with a repeat
    ((5, 7, 3), 4),          # beyond ndims(x): size 1, so n = 1
    ((5, 7, 3), ()),         # no dims: n = 1
    ((6, 5), :),             # every entry: a scalar
]

# The number of entries averaged over `dims`, as Statistics.mean counts them.
mean_length(x, dims) = dims isa Colon ? length(x) : prod(d -> size(x, d), unique(dims); init=1)

# What quire_mean should return: the exact sum over `dims` times the posit reciprocal of the
# number of entries, rounded once.
function posit_dims_mean(P, x, dims)
    s = dims isa Colon ? sum(exact(x)) : sum(exact(x); dims)
    return round_to(P, s .* exact_reciprocal(P, mean_length(x, dims)))
end

# The vision transformer's token pooling (pool=:mean), verbatim.
second_dim_mean(x) = dropdims(mean(x; dims=2); dims=2)

# The vision transformer's positional embedding, verbatim.
@concrete struct ViPosEmbedding <: AbstractLuxLayer
    embedding_size::Int
    number_patches::Int
    init
end

function ViPosEmbedding(embedding_size::Int, number_patches::Int; init=randn32)
    return ViPosEmbedding(embedding_size, number_patches, init)
end

function LuxCore.initialparameters(rng::AbstractRNG, v::ViPosEmbedding)
    return (; vectors = v.init(rng, v.embedding_size, v.number_patches))
end

(v::ViPosEmbedding)(x, ps, st) = x .+ ps.vectors, st

# The vision transformer's class token, verbatim.
function ones_batch_like(x::AbstractArray{T, N}) where {T, N}
    return fill(one(T), ntuple(_ -> 1, N - 1)..., size(x, N))
end

@concrete struct ClassTokens <: AbstractLuxLayer
    dim::Int
    init
end

ClassTokens(dim::Int; init = zeros32) = ClassTokens(dim, init)

LuxCore.initialparameters(rng::AbstractRNG, c::ClassTokens) = (; token = c.init(rng, c.dim))

function (m::ClassTokens)(x::AbstractArray{T,N}, ps, st) where {T,N}
    tokens = reshape(ps.token, :, ntuple(_ -> 1, N - 1)...) .* ones_batch_like(x)
    return cat(x, tokens; dims = Val(N - 1)), st
end

# Input sizes for a positional embedding of 6 × 5 vectors.
const POS_CASES = [
    (6, 5, 3),      # (embed, tokens, batch)
    (6, 5),         # a single sample, no batch dimension
    (6, 5, 2, 3),   # two trailing dimensions
]

# Batch normalization inputs, of size (..., channels, batch), to test QuireBatchNorm with.
const BN_CASES = [
    (6, 8),            # (features, batch), as after a Dense layer: n = 8 entries per channel
    (5, 4, 3, 2),      # WHCN: n = 40
    (7, 2, 3),         # 1D: n = 21
    (3, 4, 2, 2, 2),   # 3D: n = 48
]

big1(p) = BigFloat(Float64(p))  # one posit, exactly
round1(P, v) = P(Float64(v))    # one exact value, rounded to posit once
exact_state(st) = map(v -> v isa AbstractArray ? exact(v) : v, st)

# `x` of size (..., channels, batch) as an (L, C, B) array: channel c is `x3[:, c, :]`.
channel_view(x) = reshape(x, :, size(x, ndims(x) - 1), size(x, ndims(x)))

# What QuireBatchNorm computes, with each quire accumulation done exactly in BigFloat and
# rounded once, and every other step in posit arithmetic. Per channel of n entries, with
# r = 1 / P(n):
#     μ = round(Σ x r),  σ² = round(Σ (x - μ)²) r,  s² = σ² + ε,  s = sqrt(s²),
#     γ′ = γ / s (1 / s without γ),  y = round(γ′ (x - μ) + β).
# With `stats = (μ, σ²)` it normalises with those instead. Returns y, μ, σ² and s², s, γ′.
function reference_batchnorm(P, x, γ, β, ε; stats=nothing)
    x3 = channel_view(x)
    C, n = size(x3, 2), size(x3, 1) * size(x3, 3)
    r = posit_reciprocal(P, n)
    μ, σ² = stats === nothing ? (Vector{P}(undef, C), Vector{P}(undef, C)) : stats
    y3 = similar(x3)
    s², s, γ′ = similar(μ), similar(μ), similar(μ)
    for c in 1:C
        X = exact(x3[:, c, :])
        if stats === nothing
            μ[c] = round1(P, sum(X) * big1(r))
            σ²[c] = round1(P, sum((X .- big1(μ[c])) .^ 2)) * r
        end
        s²[c] = σ²[c] + ε
        s[c] = sqrt(s²[c])
        γ′[c] = γ === nothing ? one(P) / s[c] : γ[c] / s[c]
        shift = β === nothing ? big(0) : big1(β[c])
        y3[:, c, :] = round_to(P, big1(γ′[c]) .* (X .- big1(μ[c])) .+ shift)
    end
    return reshape(y3, size(x)), μ, σ², s², s, γ′
end

# The gradients QuireBatchNorm computes for the cotangent Δy, in the same way. Per channel:
#     Δβ = round(Σ Δy),  G = round(Σ Δy (x - μ)),  Δγ = G / s,
# and with the batch statistics (`stats === nothing`)
#     a = round(Σ Δy r),  k = γ′ (G r) / s²,  Δx = round(γ′ (Δy - a) - k (x - μ)),
# otherwise Δx = round(γ′ Δy).
function reference_batchnorm_gradients(P, x, γ, ε, Δy; stats=nothing)
    _, μ, _, s², s, γ′ = reference_batchnorm(P, x, γ, nothing, ε; stats)
    x3, Δ3 = channel_view(x), channel_view(Δy)
    r = posit_reciprocal(P, size(x3, 1) * size(x3, 3))
    Δx3, Δγ, Δβ = similar(x3), similar(μ), similar(μ)
    for c in axes(x3, 2)
        X, D = exact(x3[:, c, :]), exact(Δ3[:, c, :])
        Δβ[c] = round1(P, sum(D))
        G = round1(P, sum(D .* (X .- big1(μ[c]))))
        Δγ[c] = G / s[c]
        if stats === nothing
            a = round1(P, sum(D) * big1(r))
            k = γ′[c] * (G * r) / s²[c]
            Δx3[:, c, :] = round_to(P, big1(γ′[c]) .* (D .- big1(a)) .- big1(k) .* (X .- big1(μ[c])))
        else
            Δx3[:, c, :] = round_to(P, big1(γ′[c]) .* D)
        end
    end
    return reshape(Δx3, size(x)), Δγ, Δβ
end

# The running statistics after a training step, as QuireBatchNorm updates them: in posit
# arithmetic, m₁ = momentum, m₃ = 1 - m₁, m₂ = m₁ P(n) / (P(n) - 1), and each entry
# round(m₃ running + m₁ μ) or round(m₃ running + m₂ σ²).
function reference_running_statistics(P, rμ, rσ², μ, σ², momentum, n)
    m₁ = P(momentum)
    m₃ = one(P) - m₁
    m₂ = m₁ * P(n) / (P(n) - one(P))
    return round_to(P, big1(m₃) .* exact(rμ) .+ big1(m₁) .* exact(μ)),
        round_to(P, big1(m₃) .* exact(rσ²) .+ big1(m₂) .* exact(σ²))
end

# Random parameters and statistics for a QuireBatchNorm with C channels, and an input whose
# channels have mean around 0.3.
function batchnorm_setup(rng, P, xs)
    C = xs[end - 1]
    ps = (; scale=P.(1 .+ randn(rng, C) ./ 4), bias=randposit(rng, P, C))
    st = (; running_mean=randposit(rng, P, C), running_var=P.(0.5 .+ rand(rng, C)),
          training=Val(true))
    return ps, st, P.(randn(rng, xs...) ./ 4 .+ 0.3)
end

# Layer normalization layouts to test QuireLayerNorm with: (shape, dims, input size).
const LN_CASES = [
    ((6, 1), 1, (6, 5, 3)),          # a transformer's per-token norm: (features, tokens, batch)
    (6, :, (6, 4)),                  # Lux's default dims: the whole (features, batch) array
    ((4, 3), (1, 2), (4, 3, 2)),     # two reduced dimensions, a scale per entry of a group
    ((3, 1), 2, (3, 5, 2)),          # one scale per group, as in batch normalization
    ((4,), nothing, (4, 5, 2)),      # dims from the scale: the first ndims(x) - 2
    ((2, 3, 1), :, (2, 3, 4, 2)),    # 4D, the whole array: n = 48
]

# The reduced dimensions LuxLib chooses for `dims`, for a scale with `M` dimensions.
function reduced_dims(N, M, dims)
    dims === nothing && return Tuple(1:(N - M))
    dims isa Colon && return Tuple(1:N)
    return Tuple(dims)
end

# A scale or bias of shape `(shape..., 1)` with all `N` dimensions of the input.
pad_to(N, p) = p === nothing ? nothing : reshape(p, ntuple(d -> size(p, d), N))

# What QuireLayerNorm computes, with each quire accumulation done exactly in BigFloat and
# rounded once, and every other step in posit arithmetic. Per group of n entries (the entries
# that share every index outside the reduced dimensions R), with r = 1 / P(n):
#     μ = round(Σ x r),  σ² = round(Σ (x - μ)²) r,  s² = σ² + ε,  s = sqrt(s²),
# and every entry y = round(γ′ (x - μ) + β), with γ′ = γ ./ s (1 / s without γ) and γ, β
# broadcast against x. Returns y, μ, σ² and s², s, γ′.
function reference_layernorm(P, x, γ, β, ε, R)
    N = ndims(x)
    γ, β = pad_to(N, γ), pad_to(N, β)
    n = prod(d -> size(x, d), R)
    X = exact(x)
    μ = round_to(P, sum(X; dims=R) .* exact_reciprocal(P, n))
    σ² = round_to(P, sum((X .- exact(μ)) .^ 2; dims=R)) .* posit_reciprocal(P, n)
    s² = σ² .+ ε
    s = sqrt.(s²)
    γ′ = γ === nothing ? one(P) ./ s : γ ./ s
    shift = β === nothing ? big(0) : exact(β)
    return round_to(P, exact(γ′) .* (X .- exact(μ)) .+ shift), μ, σ², s², s, γ′
end

# The gradients QuireLayerNorm computes for the cotangent Δy, in the same way. Per group:
#     a = round(Σ Δy γ) r, a mean of products (a = round(Σ Δy r) without γ),
#     g = Δy γ, a posit product (g = Δy without γ),
#     G = round(Σ g (x - μ)),  k = (1 / s) (G r) / s²,
#     Δx = round(skip + γ′ Δy - (1 / s) a - k (x - μ)),
# where `skip` is a cotangent of x passed back through a QuireSkipConnection (0 without one),
# and for every entry of γ and β, over the entries of x it applies to,
#     Δγ = round(Σ Δy x̂),  x̂ = round((1 / s) (x - μ)),  Δβ = round(Σ Δy).
# With `rounded_g=true`, a = round(Σ g r) instead, as QuireLayerNorm computed it before
# 2026-11-29, to check that the tests can tell the two apart.
function reference_layernorm_gradients(P, x, γ, ε, Δy, R; skip=nothing, rounded_g=false)
    N = ndims(x)
    _, μ, _, s², s, γ′ = reference_layernorm(P, x, γ, nothing, ε, R)
    γN = pad_to(N, γ)
    r = posit_reciprocal(P, prod(d -> size(x, d), R))
    inv_s = one(P) ./ s
    X, D = exact(x), exact(Δy)
    g = exact(γN === nothing ? Δy : Δy .* γN)
    a = if γN === nothing || rounded_g
        round_to(P, sum(g; dims=R) .* big1(r))
    else
        round_to(P, sum(D .* exact(γN); dims=R)) .* r
    end
    G = round_to(P, sum(g .* (X .- exact(μ)); dims=R))
    k = inv_s .* (G .* r) ./ s²
    S = skip === nothing ? big(0) : exact(skip)
    Δx = round_to(P, S .+ exact(γ′) .* D .- exact(inv_s) .* exact(a) .- exact(k) .* (X .- exact(μ)))
    γ === nothing && return Δx, nothing, nothing
    x̂ = round_to(P, exact(inv_s) .* (X .- exact(μ)))
    spread = Tuple(d for d in 1:N if size(γN, d) == 1)
    Δγ = reshape(round_to(P, sum(D .* exact(x̂); dims=spread)), size(γ))
    Δβ = reshape(round_to(P, sum(D; dims=spread)), size(γ))
    return Δx, Δγ, Δβ
end

# Random parameters of shape `(shape..., 1)` and an input with mean around 0.3.
function layernorm_setup(rng, P, shape, xs)
    ps = (; scale=P.(1 .+ randn(rng, shape..., 1) ./ 4), bias=randposit(rng, P, shape..., 1))
    return ps, NamedTuple(), P.(randn(rng, xs...) ./ 4 .+ 0.3)
end

# The output round(v α) of attention with the weights α, for every head and batch entry.
function reference_values(P, v, α)
    x = Array{P,4}(undef, size(v, 1), size(v, 2), size(α, 2), size(v, 4))
    for b in axes(v, 4), h in axes(v, 2)
        x[:, h, :, b] = round_to(P, exact(v[:, h, :, b]) * exact(α[:, :, h, b]))
    end
    return x
end

# What quire_attention computes, with each quire accumulation done exactly in BigFloat and
# rounded once, and every other step in posit arithmetic. For each head, batch entry and
# query, over the keys it sees, with c = 1 / sqrt(P(dh)):
#     z = round(kᵀ q),  t = round(c z - c max(z)),  α = exp(t) / round(Σ exp(t)),
# with α = 0 for the other keys (NaR if it sees none). Then x = round(v α).
function reference_attention(P, q, k, v, mask=nothing)
    dh, H, Lq, B = size(q)
    Lk = size(k, 3)
    c = one(P) / sqrt(P(dh))
    visible = falses(Lk, Lq, H, B) .| something(mask, true)
    α = Array{P,4}(undef, Lk, Lq, H, B)
    for b in 1:B, h in 1:H
        z = round_to(P, transpose(exact(k[:, h, :, b])) * exact(q[:, h, :, b]))
        for l in 1:Lq
            keep = visible[:, l, h, b]
            if !any(keep)
                α[:, l, h, b] .= P(NaN)
                continue
            end
            e = exp.(round_to(P, exact(c) .* (exact(z[:, l]) .- exact(maximum(z[keep, l])))))
            S = round_to(P, sum(exact(e[keep])))
            α[:, l, h, b] = ifelse.(keep, e ./ S, zero(P))
        end
    end
    return reference_values(P, v, α), α
end

# The gradients quire_attention computes for the cotangent Δx of x (without dropout), in the
# same way. For each head and batch entry, with α from the forward pass,
#     Δα = round(vᵀ Δx),  Δv = round(Δx αᵀ),
#     w = round(Σ α Δα) per query,  Δt = round(α Δα - α w),
#     Δq = round(k Δt) c,  Δk = round(q Δtᵀ) c.
function reference_attention_gradients(P, q, k, v, α, Δx)
    c = one(P) / sqrt(P(size(q, 1)))
    Δq, Δk, Δv = similar(q), similar(k), similar(v)
    for b in axes(q, 4), h in axes(q, 2)
        D, A = exact(Δx[:, h, :, b]), exact(α[:, :, h, b])
        Δα = exact(round_to(P, transpose(exact(v[:, h, :, b])) * D))
        Δv[:, h, :, b] = round_to(P, D * transpose(A))
        w = exact(round_to(P, sum(A .* Δα; dims=1)))
        Δt = exact(round_to(P, A .* (Δα .- w)))
        Δq[:, h, :, b] = round_to(P, exact(k[:, h, :, b]) * Δt) .* c
        Δk[:, h, :, b] = round_to(P, exact(q[:, h, :, b]) * transpose(Δt)) .* c
    end
    return Δq, Δk, Δv
end

# The projection of x by the QuireDense parameters p, each entry rounded once.
function reference_projection(P, p, x)
    b = haskey(p, :bias) ? p.bias : zeros(P, size(p.weight, 1))
    return reshape(exact_matmul(p.weight, reshape(x, size(x, 1), :), b), :, size(x)[2:end]...)
end

split_heads(a, H) = reshape(a, size(a, 1) ÷ H, H, size(a)[2:end]...)
join_heads(a) = reshape(a, size(a, 1) * size(a, 2), size(a)[3:end]...)

# What QuireMultiHeadAttention with H heads computes, from the reference projections and
# attention. Returns y, α and the projected, split q, k, v and the attention output x.
function reference_mha(P, ps, H, q, k, v, mask=nothing)
    Q = split_heads(reference_projection(P, ps.q_proj, q), H)
    K = split_heads(reference_projection(P, ps.k_proj, k), H)
    V = split_heads(reference_projection(P, ps.v_proj, v), H)
    x, α = reference_attention(P, Q, K, V, mask)
    return reference_projection(P, ps.out_proj, join_heads(x)), α, (Q, K, V, x)
end

# The gradients QuireMultiHeadAttention (without biases) computes in self-attention on x, for
# the cotangent Δy of its output. The attention output gets round(Woᵀ Δy), and
# reference_attention_gradients gives Δq, Δk and Δv from it. The gradient of x sums over the
# three projections in one quire, Δx = round(Wqᵀ Δq + Wkᵀ Δk + Wvᵀ Δv), and each weight
# gradient is round(Δ inputᵀ).
function reference_self_attention_gradients(P, ps, H, x, Δy)
    _, α, (Q, K, V, X) = reference_mha(P, ps, H, x, x, x)
    flat(a) = reshape(a, size(a, 1), :)
    ΔX = reshape(exact_matmul(transpose(ps.out_proj.weight), flat(Δy)), size(X))
    Δp = map(d -> flat(join_heads(d)), reference_attention_gradients(P, Q, K, V, α, ΔX))
    W = (ps.q_proj.weight, ps.k_proj.weight, ps.v_proj.weight)
    Δx = round_to(P, sum(transpose(exact(w)) * exact(d) for (w, d) in zip(W, Δp)))
    ΔW = map(d -> exact_matmul(d, transpose(flat(x))), Δp)
    ΔWo = exact_matmul(flat(Δy), transpose(flat(join_heads(X))))
    return reshape(Δx, size(x)), (; q_proj=ΔW[1], k_proj=ΔW[2], v_proj=ΔW[3], out_proj=ΔWo)
end

# Inputs to MultiHeadAttention evaluated exactly: every array but a mask in BigFloat.
exact_input(x::AbstractArray) = exact(x)
exact_input(x::Tuple) = map(a -> eltype(a) == Bool ? a : exact(a), x)

# NNlib's softmax returns NaR in posit arithmetic: its maximum starts from -Inf, which is NaR.
# This is the fix from examples/lenet5_mnist/models.jl, needed only to run MultiHeadAttention
# in posits for comparison.
function NNlib.fast_maximum(x::AbstractArray{T}; dims) where {T<:Posit}
    return @fastmath reduce(max, x; dims, init=-floatmax(T))
end

# The vision transformer's encoder, verbatim.
function VisionTransformerEncoder(
    in_planes, depth, number_heads; mlp_ratio = 4.0f0, dropout_rate = 0.0f0
)
    hidden_planes = floor(Int, mlp_ratio * in_planes)
    layers = [
        Lux.Chain(
            Lux.SkipConnection(
                Lux.Chain(
                    Lux.LayerNorm((in_planes, 1); dims = 1, affine = true),
                    Lux.MultiHeadAttention(
                        in_planes; nheads = number_heads,
                        attention_dropout_probability = dropout_rate
                    ),
                    Lux.WrappedFunction(first),
                    Lux.Dropout(dropout_rate)
                ),
                +
            ),
            Lux.SkipConnection(
                Lux.Chain(
                    Lux.LayerNorm((in_planes, 1); dims = 1, affine = true),
                    Lux.Dense(in_planes => hidden_planes, NNlib.gelu),
                    Lux.Dropout(dropout_rate),
                    Lux.Dense(hidden_planes => in_planes),
                    Lux.Dropout(dropout_rate)
                ),
                +
            )
        ) for _ in 1:depth
    ]
end

# The vision transformer is tested at the size of MicroscopicVit, since the full-size one is
# too slow to run in posit arithmetic:
#     VisionTransformer(imsize = (32, 32), in_channels = in_chs, patch_size = (4,4),
#                       embed_planes = 72, depth = 5, number_heads = 6, mlp_ratio = 2.0,
#                       num_classes = targets)
# VisionTransformer builds its encoder from embed_planes, depth, number_heads and mlp_ratio,
# with its default dropout_rate = 0.1f0. The encoder takes (32 ÷ 4)² = 64 patches plus the
# class token: 65 tokens of size 72.
const MICRO_TOKENS = 65
micro_encoder(encoder; kw...) = Chain(encoder(72, 5, 6; mlp_ratio = 2.0, dropout_rate = 0.1f0, kw...))

# Every array in nested parameters or gradients, in order. Gradients of layers without
# parameters are `nothing`.
param_leaves(x::AbstractArray) = Any[x]
param_leaves(x::Union{NamedTuple,Tuple}) = reduce(vcat, map(param_leaves, collect(values(x))); init=Any[])
param_leaves(::Nothing) = Any[]

@testset "QuireLayers" begin
    @testset "construction" begin
        d = QuireDense(3 => 4, relu; posit=Posit{16,1})
        @test d isa QuireDense{P16}
        @test sprint(show, d) == "QuireDense(3 => 4, relu, posit=Posit{16,1})"
        @test sprint(show, QuireDense(3, 4; use_bias=false)) ==
            "QuireDense(3 => 4, use_bias=false, posit=Posit{32,2})"
        @test QuireDense(3 => 4) isa QuireDense{P32}  # default posit
        @test Lux.parameterlength(d) == 3 * 4 + 4
        @test Lux.parameterlength(QuireDense(3 => 4; use_bias=false)) == 3 * 4
        @test Lux.statelength(d) == 0
        @test_throws Exception QuireDense(3 => 4; posit=Posit{24,2})  # no quire for (24, 2)
    end

    @testset "initialparameters match Dense up to rounding ($P)" for P in (P8, P16, P32)
        qd = QuireDense(5 => 3, tanh; posit=P)
        ps_q, st_q = Lux.setup(Xoshiro(1), qd)
        ps_d, _ = Lux.setup(Xoshiro(1), Dense(5 => 3, tanh))
        @test ps_q.weight isa Matrix{P} && size(ps_q.weight) == (3, 5)
        @test ps_q.bias isa Vector{P} && size(ps_q.bias) == (3,)
        @test ps_q.weight == P.(ps_d.weight)
        @test ps_q.bias == P.(ps_d.bias)
        @test st_q == NamedTuple()
        @test keys(Lux.initialparameters(Xoshiro(1), QuireDense(5 => 3; use_bias=false))) ==
            (:weight,)
    end

    @testset "forward pass rounds once ($P)" for P in (P8, P16, P32)
        rng = Xoshiro(2)
        d = QuireDense(64 => 7; posit=P)
        ps, st = Lux.setup(rng, d)
        x = randposit(rng, P, 64, 5)
        y, st_out = d(x, ps, st)
        @test y isa Matrix{P} && size(y) == (7, 5)
        @test st_out === st
        @test y == exact_matmul(ps.weight, x, ps.bias)
    end

    @testset "quire result differs from naive posit arithmetic" begin
        rng = Xoshiro(3)
        A, B, c = randposit(rng, P16, 6, 200), randposit(rng, P16, 200, 6), randposit(rng, P16, 6)
        @test quire_matmul(A, B, c) == exact_matmul(A, B, c)
        @test naive_matmul(A, B, c) != exact_matmul(A, B, c)
    end

    @testset "input shapes and element types" begin
        rng = Xoshiro(4)
        d = QuireDense(4 => 3, relu; posit=P16)
        ps, st = Lux.setup(rng, d)
        x = randn(rng, Float32, 4, 2, 6)
        y3, _ = d(x, ps, st)
        @test y3 isa Array{P16,3} && size(y3) == (3, 2, 6)
        @test size(y3)[2:end] == size(x)[2:end]
        @test Lux.outputsize(d, x, rng) == (3, 2)
        ym, _ = d(reshape(x, 4, :), ps, st)
        @test reshape(ym, 3, 2, 6) == y3
        yv, _ = d(x[:, 1, 1], ps, st)
        @test yv isa Vector{P16} && yv == y3[:, 1, 1]
        @test d(P16.(x), ps, st)[1] == y3  # Float32 input is rounded to posit first
        @test all(>=(zero(P16)), y3)       # relu
    end

    @testset "use_bias=false" begin
        rng = Xoshiro(5)
        d = QuireDense(8 => 2; posit=P16, use_bias=false)
        ps, st = Lux.setup(rng, d)
        x = randposit(rng, P16, 8, 3)
        @test d(x, ps, st)[1] == exact_matmul(ps.weight, x)
    end

    @testset "gradients round once" begin
        rng = Xoshiro(6)
        d = QuireDense(10 => 4; posit=P16)
        ps, st = Lux.setup(rng, d)
        x = randposit(rng, P16, 10, 3)
        C = randposit(rng, P16, 4, 3)
        # For loss = sum(C .* y), the cotangent of y is exactly C.
        (gx, gps) = Zygote.gradient((x, ps) -> sum(C .* first(d(x, ps, st))), x, ps)
        @test gps.weight isa Matrix{P16} && gx isa Matrix{P16}
        @test gps.weight == exact_matmul(C, permutedims(x))
        @test gx == exact_matmul(permutedims(ps.weight), C)
        @test gps.bias == vec(exact_matmul(C, ones(P16, 3, 1)))
    end

    @testset "gradients agree with Float64 Dense" begin
        rng = Xoshiro(7)
        d = QuireDense(6 => 5, tanh; posit=P32)
        ps, st = Lux.setup(rng, d)
        x = randposit(rng, P32, 6, 4)
        loss(m, x, ps, st) = sum(abs2, first(m(x, ps, st)))
        gx, gps = Zygote.gradient((x, ps) -> loss(d, x, ps, st), x, ps)

        ref = Dense(6 => 5, tanh)
        ps64 = map(p -> Float64.(p), ps)
        rx, rps = Zygote.gradient((x, ps) -> loss(ref, x, ps, st), Float64.(x), ps64)
        @test Float64.(gx) ≈ rx rtol = 1e-6
        @test Float64.(gps.weight) ≈ rps.weight rtol = 1e-6
        @test Float64.(gps.bias) ≈ rps.bias rtol = 1e-6
    end

    @testset "Float32 inputs and parameters get Float32 gradients" begin
        rng = Xoshiro(8)
        d = QuireDense(3 => 2, relu; posit=P16)
        ps32 = map(p -> Float32.(p), first(Lux.setup(rng, d)))
        x = randn(rng, Float32, 3, 4)
        gx, gps = Zygote.gradient((x, ps) -> sum(first(d(x, ps, NamedTuple()))), x, ps32)
        @test gx isa Matrix{Float32}
        @test gps.weight isa Matrix{Float32} && gps.bias isa Vector{Float32}
    end

    @testset "trains inside a Chain" begin
        rng = Xoshiro(9)
        model = Chain(QuireDense(2 => 8, tanh; posit=P32), QuireDense(8 => 1; posit=P32))
        ps, st = Lux.setup(rng, model)
        x = randn(rng, Float32, 2, 32)
        y = sum(x; dims=1) .* 0.5f0
        loss(ps) = sum(abs2, first(model(x, ps, st)) .- y) / length(y)
        opt = Optimisers.setup(Optimisers.Adam(0.01f0), ps)
        loss0 = Float64(loss(ps))
        for _ in 1:100
            g = only(Zygote.gradient(loss, ps))
            opt, ps = Optimisers.update(opt, ps, g)
        end
        @test eltype(ps.layer_1.weight) === P32
        @test Float64(loss(ps)) < loss0 / 10
    end

    @testset "QuireConv" begin
        @testset "construction" begin
            c = QuireConv((5, 5), 1 => 6, relu; pad=2, posit=Posit{16,1})
            @test c isa QuireConv{P16}
            @test sprint(show, c) == "QuireConv((5, 5), 1 => 6, relu, pad=2, posit=Posit{16,1})"
            @test QuireConv((3, 3), 2 => 2) isa QuireConv{P32}  # default posit
            for (k, ch, kw, _) in CONV_CASES
                qc, lc = QuireConv(k, ch; posit=P16, kw...), Conv(k, ch; kw...)
                @test sprint(show, qc) == "Quire" * chop(sprint(show, lc)) * ", posit=Posit{16,1})"
                @test Lux.parameterlength(qc) == Lux.parameterlength(lc)
                @test Lux.statelength(qc) == 0
            end
            @test Lux.parameterlength(QuireConv((3, 3), 2 => 4; use_bias=false)) == 3 * 3 * 2 * 4
            @test_throws Exception QuireConv((3, 3), 2 => 4; posit=Posit{24,2})  # no quire
            @test_throws DimensionMismatch QuireConv((3, 3), 3 => 4; groups=2)
        end

        @testset "initialparameters match Conv up to rounding ($P)" for P in (P8, P16, P32)
            qc = QuireConv((3, 3), 4 => 6, tanh; groups=2, posit=P)
            ps_q, st_q = Lux.setup(Xoshiro(1), qc)
            ps_c, _ = Lux.setup(Xoshiro(1), Conv((3, 3), 4 => 6, tanh; groups=2))
            @test ps_q.weight isa Array{P,4} && size(ps_q.weight) == (3, 3, 2, 6)
            @test ps_q.bias isa Vector{P} && size(ps_q.bias) == (6,)
            @test ps_q.weight == P.(ps_c.weight)
            @test ps_q.bias == P.(ps_c.bias)
            @test st_q == NamedTuple()
            @test keys(Lux.initialparameters(Xoshiro(1), QuireConv((3, 3), 4 => 6; use_bias=false))) ==
                (:weight,)
        end

        @testset "forward pass rounds once ($P, $k, $kw)" for P in (P8, P16, P32),
                                                             (k, ch, kw, xs) in CONV_CASES
            rng = Xoshiro(2)
            qc, lc = QuireConv(k, ch; posit=P, kw...), Conv(k, ch; kw...)
            ps, st = Lux.setup(rng, qc)
            x = randposit(rng, P, xs...)
            y, st_out = qc(x, ps, st)
            @test y isa Array{P,length(xs)}
            @test st_out === st
            @test y == round_to(P, exact_apply(lc, x, ps, st))
            @test Lux.outputsize(qc, x, rng) == Lux.outputsize(lc, x, rng) == size(y)[1:(end - 1)]
        end

        @testset "quire result differs from Conv in posit arithmetic" begin
            rng = Xoshiro(3)
            qc, lc = QuireConv((3, 3), 16 => 4; posit=P16), Conv((3, 3), 16 => 4)
            ps, st = Lux.setup(rng, qc)
            x = randposit(rng, P16, 8, 8, 16, 2)
            exact_y = round_to(P16, exact_apply(lc, x, ps, st))
            @test first(qc(x, ps, st)) == exact_y
            @test first(lc(x, ps, st)) != exact_y  # Conv with posit parameters rounds per op
        end

        @testset "activation, input types and use_bias=false" begin
            rng = Xoshiro(4)
            qc = QuireConv((3, 3), 2 => 3, relu; posit=P16, pad=1)
            ps, st = Lux.setup(rng, qc)
            x = randn(rng, Float32, 5, 5, 2, 3)
            y, _ = qc(x, ps, st)
            @test y isa Array{P16,4} && size(y) == (5, 5, 3, 3)
            @test qc(P16.(x), ps, st)[1] == y  # Float32 input is rounded to posit first
            @test y == relu.(first(QuireConv((3, 3), 2 => 3; posit=P16, pad=1)(x, ps, st)))
            @test all(>=(zero(P16)), y)

            nb = QuireConv((3, 3), 2 => 3; posit=P16, use_bias=false)
            ps_nb, st_nb = Lux.setup(rng, nb)
            xp = randposit(rng, P16, 5, 5, 2, 3)
            ref = round_to(P16, exact_apply(Conv((3, 3), 2 => 3; use_bias=false), xp, ps_nb, st_nb))
            @test first(nb(xp, ps_nb, st_nb)) == ref
        end

        @testset "quire_conv checks sizes" begin
            x, w = zeros(P16, 5, 5, 2, 1), zeros(P16, 3, 3, 2, 4)
            cdims = DenseConvDims(x, w)
            @test size(quire_conv(x, w, cdims)) == (3, 3, 4, 1)
            @test size(quire_conv(zeros(P16, 5, 5, 2, 7), w, cdims)) == (3, 3, 4, 7)
            @test_throws DimensionMismatch quire_conv(zeros(P16, 6, 5, 2, 1), w, cdims)
            @test_throws DimensionMismatch quire_conv(x, zeros(P16, 3, 3, 2, 3), cdims)
            @test_throws DimensionMismatch quire_conv(x, w, cdims, zeros(P16, 3))
        end

        @testset "gradients round once ($k, $kw)" for (k, ch, kw, xs) in CONV_CASES
            rng = Xoshiro(5)
            qc, lc = QuireConv(k, ch; posit=P16, kw...), Conv(k, ch; kw...)
            ps, st = Lux.setup(rng, qc)
            x = randposit(rng, P16, xs...)
            C = randposit(rng, P16, size(first(qc(x, ps, st)))...)
            # For loss = sum(C .* y), the cotangent of y is exactly C, so each gradient entry
            # is a sum of exact products: the BigFloat gradient rounded once.
            gx, gps = Zygote.gradient((x, ps) -> sum(C .* first(qc(x, ps, st))), x, ps)
            rx, rps = Zygote.gradient(
                (x, ps) -> sum(exact(C) .* first(lc(x, ps, st))), exact(x), map(exact, ps)
            )
            @test gx isa Array{P16,length(xs)} && gps.weight isa Array{P16,length(xs)}
            @test gx == round_to(P16, rx)
            @test gps.weight == round_to(P16, rps.weight)
            @test gps.bias == round_to(P16, rps.bias)
        end

        @testset "gradients agree with Float64 Conv" begin
            rng = Xoshiro(6)
            qc = QuireConv((3, 3), 3 => 4, tanh; posit=P32, stride=2, pad=1)
            ps, st = Lux.setup(rng, qc)
            x = randposit(rng, P32, 7, 6, 3, 2)
            loss(m, x, ps) = sum(abs2, first(m(x, ps, st)))
            gx, gps = Zygote.gradient((x, ps) -> loss(qc, x, ps), x, ps)

            ref = Conv((3, 3), 3 => 4, tanh; stride=2, pad=1)
            rx, rps = Zygote.gradient((x, ps) -> loss(ref, x, ps), Float64.(x), map(p -> Float64.(p), ps))
            @test Float64.(gx) ≈ rx rtol = 1e-6
            @test Float64.(gps.weight) ≈ rps.weight rtol = 1e-6
            @test Float64.(gps.bias) ≈ rps.bias rtol = 1e-6
        end

        @testset "Float32 inputs and parameters get Float32 gradients" begin
            rng = Xoshiro(7)
            qc = QuireConv((2, 2), 2 => 3, relu; posit=P16)
            ps32 = map(p -> Float32.(p), first(Lux.setup(rng, qc)))
            x = randn(rng, Float32, 4, 4, 2, 2)
            gx, gps = Zygote.gradient((x, ps) -> sum(first(qc(x, ps, NamedTuple()))), x, ps32)
            @test gx isa Array{Float32,4}
            @test gps.weight isa Array{Float32,4} && gps.bias isa Vector{Float32}
        end

        @testset "trains inside a Chain with QuireDense" begin
            rng = Xoshiro(8)
            model = Chain(
                QuireConv((3, 3), 1 => 4, tanh; posit=P32),
                FlattenLayer(),
                QuireDense(64 => 1; posit=P32),
            )
            ps, st = Lux.setup(rng, model)
            x = randn(rng, Float32, 6, 6, 1, 16)
            y = reshape(sum(x; dims=(1, 2, 3)) .* 0.1f0, 1, :)
            loss(ps) = sum(abs2, first(model(x, ps, st)) .- y) / length(y)
            opt = Optimisers.setup(Optimisers.Adam(0.01f0), ps)
            loss0 = Float64(loss(ps))
            for _ in 1:100
                g = only(Zygote.gradient(loss, ps))
                opt, ps = Optimisers.update(opt, ps, g)
            end
            @test eltype(ps.layer_1.weight) === P32
            @test Float64(loss(ps)) < loss0 / 10
        end
    end

    @testset "QuireMeanPool" begin
        nt = NamedTuple()  # the parameters and the state of a pooling layer

        @testset "construction" begin
            m = QuireMeanPool((2, 2); posit=Posit{16,1})
            @test m isa QuireMeanPool{P16}
            @test sprint(show, m) == "QuireMeanPool((2, 2), posit=Posit{16,1})"
            @test QuireMeanPool((2, 2)) isa QuireMeanPool{P32}  # default posit
            for (k, kw, _) in POOL_CASES
                qp, lp = QuireMeanPool(k; posit=P16, kw...), MeanPool(k; kw...)
                @test sprint(show, qp) == "Quire" * chop(sprint(show, lp)) * ", posit=Posit{16,1})"
                @test Lux.setup(Xoshiro(1), qp) == Lux.setup(Xoshiro(1), lp) == (nt, nt)
                @test Lux.parameterlength(qp) == 0
                @test Lux.statelength(qp) == 0
            end
            @test QuireMeanPool((3, 2); pad=1).pad == (1, 1, 1, 1)
            @test QuireMeanPool((3, 2); pad=SamePad(), dilation=(2, 1)).pad == (2, 2, 1, 0)
            @test_throws Exception QuireMeanPool((2, 2); posit=Posit{24,2})  # no quire
            @test_throws DimensionMismatch QuireMeanPool((2, 2); stride=(1, 2, 3))
            @test_throws DimensionMismatch QuireMeanPool((2, 2); dilation=(2,))
            @test_throws DimensionMismatch QuireMeanPool((2, 2); pad=(1, 2, 3))
        end

        @testset "forward pass rounds once ($P, $k, $kw)" for P in (P8, P16, P32),
                                                             (k, kw, xs) in POOL_CASES
            rng = Xoshiro(2)
            qp, lp = QuireMeanPool(k; posit=P, kw...), MeanPool(k; kw...)
            x = randposit(rng, P, xs...)
            y, st_out = qp(x, nt, nt)
            @test y isa Array{P,length(xs)}
            @test st_out === nt
            @test y == posit_mean(P, k, exact_apply(lp, x, nt, nt))
            @test Lux.outputsize(qp, x, rng) == Lux.outputsize(lp, x, rng) == size(y)[1:(end - 1)]
        end

        @testset "a power of two window gives the mean rounded once ($P)" for P in (P8, P16, P32)
            rng = Xoshiro(3)
            x = randposit(rng, P, 8, 8, 3, 2)
            y = first(QuireMeanPool((2, 4); posit=P)(x, nt, nt))
            X = exact(x)
            means = [sum(X[(2i - 1):(2i), (4j - 3):(4j), c, n]) / 8
                     for i in 1:4, j in 1:2, c in 1:3, n in 1:2]
            @test y == round_to(P, means)
        end

        @testset "other windows multiply the exact sum by 1 / P(n) ($P)" for P in (P8, P16, P32)
            rng = Xoshiro(3)
            x = randposit(rng, P, 9, 6, 3, 2)
            y = first(QuireMeanPool((3, 3); posit=P)(x, nt, nt))
            X = exact(x)
            sums = [sum(X[(3i - 2):(3i), (3j - 2):(3j), c, n])
                    for i in 1:3, j in 1:2, c in 1:3, n in 1:2]
            @test y == round_to(P, sums .* exact_reciprocal(P, 9))
        end

        @testset "quire result differs from MeanPool in posit arithmetic" begin
            rng = Xoshiro(3)
            qp, lp = QuireMeanPool((2, 2); posit=P16), MeanPool((2, 2))
            x = randposit(rng, P16, 8, 8, 4, 2)
            exact_y = round_to(P16, exact_apply(lp, x, nt, nt))
            @test first(qp(x, nt, nt)) == exact_y
            @test first(lp(x, nt, nt)) != exact_y  # MeanPool with posit input rounds per op
        end

        @testset "input types and padding" begin
            rng = Xoshiro(4)
            qp = QuireMeanPool((2, 2); posit=P16, pad=1)
            x = randn(rng, Float32, 4, 4, 2, 3)
            y, _ = qp(x, nt, nt)
            @test y isa Array{P16,4} && size(y) == (3, 3, 2, 3)
            @test qp(P16.(x), nt, nt)[1] == y  # Float32 input is rounded to posit first
            # A corner window holds one entry of x and three of padding, which count: x / 4.
            @test y[1, 1, :, :] == P16.(x[1, 1, :, :]) .* P16(0.25)
            @test_throws Exception qp(x[:, :, :, 1], nt, nt)  # needs ndims(x) == 4
        end

        @testset "quire_meanpool checks sizes" begin
            x = zeros(P16, 6, 4, 2, 1)
            pdims = PoolDims(x, (2, 2))
            @test size(quire_meanpool(x, pdims)) == (3, 2, 2, 1)
            @test size(quire_meanpool(zeros(P16, 6, 4, 2, 7), pdims)) == (3, 2, 2, 7)
            @test_throws DimensionMismatch quire_meanpool(zeros(P16, 5, 4, 2, 1), pdims)
            @test_throws DimensionMismatch quire_meanpool(zeros(P16, 6, 4, 3, 1), pdims)
        end

        @testset "gradients round once ($k, $kw)" for (k, kw, xs) in POOL_CASES
            rng = Xoshiro(5)
            qp, lp = QuireMeanPool(k; posit=P16, kw...), MeanPool(k; kw...)
            x = randposit(rng, P16, xs...)
            C = randposit(rng, P16, size(first(qp(x, nt, nt)))...)
            # For loss = sum(C .* y), the cotangent of y is exactly C. Each gradient entry is
            # the entry of C of its window divided by P(n), or, in several windows, the mean
            # pooling of the exact sum of their entries of C, as in the forward pass.
            gx = only(Zygote.gradient(x -> sum(C .* first(qp(x, nt, nt))), x))
            rx = only(Zygote.gradient(x -> sum(exact(C) .* first(lp(x, nt, nt))), exact(x)))
            @test gx isa Array{P16,length(xs)}
            @test gx == posit_mean_gradient(P16, k, rx, window_counts(lp, x, k))
        end

        @testset "an entry in one window gets the exact quotient, rounded once" begin
            rng = Xoshiro(5)
            qp = QuireMeanPool((7, 7); posit=P16)
            x = randposit(rng, P16, 14, 14, 8, 4)
            C = randposit(rng, P16, 2, 2, 8, 4)
            gx = only(Zygote.gradient(x -> sum(C .* first(qp(x, nt, nt))), x))
            window(i) = cld(i, 7)
            quotients = round_to(P16, exact(C) ./ 49)  # P16(49) == 49
            @test gx == [quotients[window(i), window(j), c, n]
                         for i in 1:14, j in 1:14, c in 1:8, n in 1:4]
            # C times the posit 1 / P(49) differs from it: the test tells the two apart.
            @test C .* posit_reciprocal(P16, 49) != quotients
        end

        @testset "gradients agree with Float64 MeanPool" begin
            rng = Xoshiro(6)
            qp = QuireMeanPool((3, 3); posit=P32, stride=2, pad=1)
            ref = MeanPool((3, 3); stride=2, pad=1)
            x = randposit(rng, P32, 7, 6, 3, 2)
            loss(m, x) = sum(abs2, first(m(x, nt, nt)))
            gx = only(Zygote.gradient(x -> loss(qp, x), x))
            rx = only(Zygote.gradient(x -> loss(ref, x), Float64.(x)))
            @test Float64.(gx) ≈ rx rtol = 1e-6
        end

        @testset "Float32 inputs get Float32 gradients" begin
            rng = Xoshiro(7)
            qp = QuireMeanPool((2, 2); posit=P16)
            x = randn(rng, Float32, 4, 4, 2, 2)
            gx = only(Zygote.gradient(x -> sum(first(qp(x, nt, nt))), x))
            @test gx isa Array{Float32,4}
            @test gx == fill(0.25f0, size(x))  # every entry is a quarter of exactly one window
        end

        @testset "trains inside a Chain with QuireConv and QuireDense" begin
            rng = Xoshiro(8)
            model = Chain(
                QuireConv((3, 3), 1 => 4, tanh; posit=P32),
                QuireMeanPool((2, 2); posit=P32),
                FlattenLayer(),
                QuireDense(16 => 1; posit=P32),
            )
            ps, st = Lux.setup(rng, model)
            x = randn(rng, Float32, 6, 6, 1, 16)
            y = reshape(sum(x; dims=(1, 2, 3)) .* 0.1f0, 1, :)
            loss(ps) = sum(abs2, first(model(x, ps, st)) .- y) / length(y)
            opt = Optimisers.setup(Optimisers.Adam(0.01f0), ps)
            loss0 = Float64(loss(ps))
            for _ in 1:100
                g = only(Zygote.gradient(loss, ps))
                opt, ps = Optimisers.update(opt, ps, g)
            end
            @test ps.layer_2 == nt
            @test Float64(loss(ps)) < loss0 / 10
        end
    end

    @testset "QuireAdaptiveMeanPool" begin
        nt = NamedTuple()  # the parameters and the state of a pooling layer

        @testset "construction" begin
            m = QuireAdaptiveMeanPool((3, 3); posit=Posit{16,1})
            @test m isa QuireAdaptiveMeanPool{P16}
            @test sprint(show, m) == "QuireAdaptiveMeanPool((3, 3), posit=Posit{16,1})"
            @test QuireAdaptiveMeanPool((2, 2)) isa QuireAdaptiveMeanPool{P32}  # default posit
            for (o, _, _) in ADAPTIVE_CASES
                qa, la = QuireAdaptiveMeanPool(o; posit=P16), AdaptiveMeanPool(o)
                @test sprint(show, qa) == "Quire" * chop(sprint(show, la)) * ", posit=Posit{16,1})"
                @test Lux.setup(Xoshiro(1), qa) == Lux.setup(Xoshiro(1), la) == (nt, nt)
                @test Lux.parameterlength(qa) == 0
                @test Lux.statelength(qa) == 0
            end
            @test_throws Exception QuireAdaptiveMeanPool((2, 2); posit=Posit{24,2})  # no quire
            @test_throws ArgumentError QuireAdaptiveMeanPool((2, 0))
        end

        @testset "forward pass rounds once ($P, $o, $xs)" for P in (P8, P16, P32),
                                                             (o, xs, window) in ADAPTIVE_CASES
            rng = Xoshiro(2)
            qa, la = QuireAdaptiveMeanPool(o; posit=P), AdaptiveMeanPool(o)
            x = randposit(rng, P, xs...)
            y, st_out = qa(x, nt, nt)
            @test y isa Array{P,length(xs)} && size(y) == (o..., xs[end - 1], xs[end])
            @test st_out === nt
            @test y == posit_mean(P, window, exact_apply(la, x, nt, nt))
            @test Lux.outputsize(qa, x, rng) == Lux.outputsize(la, x, rng) == size(y)[1:(end - 1)]
        end

        @testset "the window follows the input size ($P)" for P in (P8, P16, P32)
            rng = Xoshiro(3)
            qa = QuireAdaptiveMeanPool((2, 3); posit=P)
            for w in 1:4  # a (2w, 3w) input is pooled in w × w windows
                x = randposit(rng, P, 2w, 3w, 2, 2)
                @test first(qa(x, nt, nt)) == first(QuireMeanPool((w, w); posit=P)(x, nt, nt))
            end
        end

        @testset "pooling to (1, 1) gives the global mean ($P)" for P in (P8, P16, P32)
            rng = Xoshiro(3)
            qa = QuireAdaptiveMeanPool((1, 1); posit=P)
            channel_sums(x) = dropdims(sum(exact(x); dims=(1, 2)); dims=(1, 2))
            x = randposit(rng, P, 4, 8, 3, 2)  # 32 entries: the mean, rounded once
            y = first(qa(x, nt, nt))
            @test size(y) == (1, 1, 3, 2)
            @test y[1, 1, :, :] == round_to(P, channel_sums(x) ./ 32)
            x = randposit(rng, P, 5, 5, 3, 2)  # 25 entries: the sum times 1 / P(25), rounded once
            @test first(qa(x, nt, nt))[1, 1, :, :] ==
                round_to(P, channel_sums(x) .* exact_reciprocal(P, 25))
        end

        @testset "quire result differs from AdaptiveMeanPool in posit arithmetic" begin
            rng = Xoshiro(3)
            qa, la = QuireAdaptiveMeanPool((2, 2); posit=P16), AdaptiveMeanPool((2, 2))
            x = randposit(rng, P16, 8, 8, 4, 2)
            exact_y = round_to(P16, exact_apply(la, x, nt, nt))
            @test first(qa(x, nt, nt)) == exact_y
            @test first(la(x, nt, nt)) != exact_y  # AdaptiveMeanPool with posit input rounds per op
        end

        @testset "input types and sizes" begin
            rng = Xoshiro(4)
            qa = QuireAdaptiveMeanPool((2, 3); posit=P16)
            x = randn(rng, Float32, 6, 7, 2, 3)
            y, _ = qa(x, nt, nt)
            @test y isa Array{P16,4} && size(y) == (2, 3, 2, 3)
            @test qa(P16.(x), nt, nt)[1] == y  # Float32 input is rounded to posit first
            @test size(first(qa(randn(rng, Float32, 9, 3, 1, 2), nt, nt))) == (2, 3, 1, 2)
            @test_throws DimensionMismatch qa(x[:, :, :, 1], nt, nt)  # needs ndims(x) == 4
            @test_throws DimensionMismatch qa(randn(rng, Float32, 6, 2, 2, 3), nt, nt)  # 2 < 3
            @test_throws DimensionMismatch Lux.outputsize(qa, randn(rng, Float32, 1, 7, 2, 3), rng)
        end

        @testset "gradients round once ($o, $xs)" for (o, xs, window) in ADAPTIVE_CASES
            rng = Xoshiro(5)
            qa, la = QuireAdaptiveMeanPool(o; posit=P16), AdaptiveMeanPool(o)
            x = randposit(rng, P16, xs...)
            C = randposit(rng, P16, size(first(qa(x, nt, nt)))...)
            # For loss = sum(C .* y), the cotangent of y is exactly C. Each gradient entry is
            # the entry of C of its window divided by P(n), or, in several windows, the mean
            # pooling of the exact sum of their entries of C, as in the forward pass.
            gx = only(Zygote.gradient(x -> sum(C .* first(qa(x, nt, nt))), x))
            rx = only(Zygote.gradient(x -> sum(exact(C) .* first(la(x, nt, nt))), exact(x)))
            @test gx isa Array{P16,length(xs)}
            @test gx == posit_mean_gradient(P16, window, rx, window_counts(la, x, window))
        end

        @testset "gradients agree with Float64 AdaptiveMeanPool" begin
            rng = Xoshiro(6)
            qa, ref = QuireAdaptiveMeanPool((3, 3); posit=P32), AdaptiveMeanPool((3, 3))
            x = randposit(rng, P32, 7, 9, 3, 2)
            loss(m, x) = sum(abs2, first(m(x, nt, nt)))
            gx = only(Zygote.gradient(x -> loss(qa, x), x))
            rx = only(Zygote.gradient(x -> loss(ref, x), Float64.(x)))
            @test Float64.(gx) ≈ rx rtol = 1e-6
        end

        @testset "Float32 inputs get Float32 gradients" begin
            rng = Xoshiro(7)
            qa = QuireAdaptiveMeanPool((2, 2); posit=P16)
            x = randn(rng, Float32, 4, 8, 2, 2)
            gx = only(Zygote.gradient(x -> sum(first(qa(x, nt, nt))), x))
            @test gx isa Array{Float32,4}
            @test gx == fill(0.125f0, size(x))  # every entry is an eighth of exactly one window
        end

        @testset "trains inside a Chain with QuireConv and QuireDense" begin
            rng = Xoshiro(8)
            model = Chain(
                QuireConv((3, 3), 1 => 4, tanh; posit=P32),
                QuireAdaptiveMeanPool((2, 2); posit=P32),
                FlattenLayer(),
                QuireDense(16 => 1; posit=P32),
            )
            ps, st = Lux.setup(rng, model)
            x = randn(rng, Float32, 8, 8, 1, 16)  # 6 × 6 after the convolution: 3 × 3 windows
            y = reshape(sum(x; dims=(1, 2, 3)) .* 0.1f0, 1, :)
            loss(ps) = sum(abs2, first(model(x, ps, st)) .- y) / length(y)
            opt = Optimisers.setup(Optimisers.Adam(0.01f0), ps)
            loss0 = Float64(loss(ps))
            for _ in 1:100
                g = only(Zygote.gradient(loss, ps))
                opt, ps = Optimisers.update(opt, ps, g)
            end
            @test ps.layer_2 == nt
            @test Float64(loss(ps)) < loss0 / 10
            # The same model takes inputs of other sizes.
            @test size(first(model(randn(rng, Float32, 11, 7, 1, 3), ps, st))) == (1, 3)
        end
    end

    @testset "QuireGlobalMeanPool" begin
        nt = NamedTuple()  # the parameters and the state of a pooling layer
        spatial(xs) = xs[1:(end - 2)]

        @testset "construction" begin
            m = QuireGlobalMeanPool(; posit=Posit{16,1})
            @test m isa QuireGlobalMeanPool{P16}
            @test sprint(show, m) == "QuireGlobalMeanPool(posit=Posit{16,1})"
            @test sprint(show, GlobalMeanPool()) == "GlobalMeanPool()"
            @test QuireGlobalMeanPool() isa QuireGlobalMeanPool{P32}  # default posit
            @test Lux.setup(Xoshiro(1), m) == Lux.setup(Xoshiro(1), GlobalMeanPool()) == (nt, nt)
            @test Lux.parameterlength(m) == 0
            @test Lux.statelength(m) == 0
            @test_throws Exception QuireGlobalMeanPool(; posit=Posit{24,2})  # no quire
        end

        @testset "forward pass rounds once ($P, $xs)" for P in (P8, P16, P32), xs in GLOBAL_CASES
            rng = Xoshiro(2)
            qg, lg = QuireGlobalMeanPool(; posit=P), GlobalMeanPool()
            x = randposit(rng, P, xs...)
            y, st_out = qg(x, nt, nt)
            @test y isa Array{P,length(xs)} && size(y) == (map(one, spatial(xs))..., xs[(end - 1):end]...)
            @test st_out === nt
            @test y == posit_mean(P, spatial(xs), exact_apply(lg, x, nt, nt))
            @test Lux.outputsize(qg, x, rng) == Lux.outputsize(lg, x, rng) == size(y)[1:(end - 1)]
        end

        @testset "the mean of each channel, from the exact sum ($P)" for P in (P8, P16, P32)
            rng = Xoshiro(3)
            qg = QuireGlobalMeanPool(; posit=P)
            channel_sums(x) = dropdims(sum(exact(x); dims=(1, 2)); dims=(1, 2))
            x = randposit(rng, P, 4, 8, 3, 2)  # 32 entries: the mean, rounded once
            @test first(qg(x, nt, nt))[1, 1, :, :] == round_to(P, channel_sums(x) ./ 32)
            x = randposit(rng, P, 7, 7, 3, 2)  # 49 entries: the sum times 1 / P(49), rounded once
            @test first(qg(x, nt, nt))[1, 1, :, :] ==
                round_to(P, channel_sums(x) .* exact_reciprocal(P, 49))
        end

        @testset "the window follows the input size ($P)" for P in (P8, P16, P32)
            rng = Xoshiro(3)
            qg = QuireGlobalMeanPool(; posit=P)
            for xs in ((3, 5, 2, 2), (6, 6, 2, 2), (9, 2, 1, 3))
                x = randposit(rng, P, xs...)
                y = first(qg(x, nt, nt))
                @test y == first(QuireMeanPool(spatial(xs); posit=P)(x, nt, nt))
                @test y == first(QuireAdaptiveMeanPool((1, 1); posit=P)(x, nt, nt))
            end
        end

        @testset "quire result differs from GlobalMeanPool in posit arithmetic" begin
            rng = Xoshiro(3)
            qg, lg = QuireGlobalMeanPool(; posit=P16), GlobalMeanPool()
            x = randposit(rng, P16, 8, 8, 4, 2)
            exact_y = round_to(P16, exact_apply(lg, x, nt, nt))
            @test first(qg(x, nt, nt)) == exact_y
            @test first(lg(x, nt, nt)) != exact_y  # GlobalMeanPool with posit input rounds per op
        end

        @testset "input types and sizes" begin
            rng = Xoshiro(4)
            qg = QuireGlobalMeanPool(; posit=P16)
            x = randn(rng, Float32, 6, 7, 2, 3)
            y, _ = qg(x, nt, nt)
            @test y isa Array{P16,4} && size(y) == (1, 1, 2, 3)
            @test qg(P16.(x), nt, nt)[1] == y  # Float32 input is rounded to posit first
            @test size(first(qg(randn(rng, Float32, 9, 3, 1, 2), nt, nt))) == (1, 1, 1, 2)
            x2 = randn(rng, Float32, 6, 7)
            @test_throws DimensionMismatch qg(x2, nt, nt)  # no spatial dimension
            @test_throws DimensionMismatch Lux.outputsize(qg, x2, rng)
            @test_throws MethodError GlobalMeanPool()(x2, nt, nt)  # Lux fails here too
        end

        @testset "gradients round once ($xs)" for xs in GLOBAL_CASES
            rng = Xoshiro(5)
            qg, lg = QuireGlobalMeanPool(; posit=P16), GlobalMeanPool()
            x = randposit(rng, P16, xs...)
            C = randposit(rng, P16, size(first(qg(x, nt, nt)))...)
            # For loss = sum(C .* y), the cotangent of y is exactly C. Each entry of x lies in
            # exactly one window, so its gradient is the quotient C / P(n), rounded once.
            gx = only(Zygote.gradient(x -> sum(C .* first(qg(x, nt, nt))), x))
            rx = only(Zygote.gradient(x -> sum(exact(C) .* first(lg(x, nt, nt))), exact(x)))
            @test gx isa Array{P16,length(xs)}
            @test gx == posit_mean_gradient(P16, spatial(xs), rx, window_counts(lg, x, spatial(xs)))
            @test gx == round_to(P16, zero(exact(x)) .+ exact(C) ./ big1(P16(prod(spatial(xs)))))
        end

        @testset "gradients agree with Float64 GlobalMeanPool" begin
            rng = Xoshiro(6)
            qg, ref = QuireGlobalMeanPool(; posit=P32), GlobalMeanPool()
            x = randposit(rng, P32, 7, 9, 3, 2)
            loss(m, x) = sum(abs2, first(m(x, nt, nt)))
            gx = only(Zygote.gradient(x -> loss(qg, x), x))
            rx = only(Zygote.gradient(x -> loss(ref, x), Float64.(x)))
            @test Float64.(gx) ≈ rx rtol = 1e-6
        end

        @testset "Float32 inputs get Float32 gradients" begin
            rng = Xoshiro(7)
            qg = QuireGlobalMeanPool(; posit=P16)
            x = randn(rng, Float32, 4, 8, 2, 2)
            gx = only(Zygote.gradient(x -> sum(first(qg(x, nt, nt))), x))
            @test gx isa Array{Float32,4}
            @test gx == fill(1.0f0 / 32, size(x))  # every entry is 1/32 of its channel's mean
        end

        @testset "trains inside a Chain with QuireConv and QuireDense" begin
            rng = Xoshiro(8)
            model = Chain(
                QuireConv((3, 3), 1 => 4, tanh; posit=P32),
                QuireGlobalMeanPool(; posit=P32),
                FlattenLayer(),
                QuireDense(4 => 1; posit=P32),
            )
            ps, st = Lux.setup(rng, model)
            x = randn(rng, Float32, 8, 8, 1, 16)  # 6 × 6 after the convolution
            # The 6 × 6 entries under the centre tap: a target a global mean can represent.
            y = reshape(sum(x[2:7, 2:7, :, :]; dims=(1, 2, 3)) .* 0.1f0, 1, :)
            loss(ps) = sum(abs2, first(model(x, ps, st)) .- y) / length(y)
            opt = Optimisers.setup(Optimisers.Adam(0.01f0), ps)
            loss0 = Float64(loss(ps))
            for _ in 1:100
                g = only(Zygote.gradient(loss, ps))
                opt, ps = Optimisers.update(opt, ps, g)
            end
            @test ps.layer_2 == nt
            @test Float64(loss(ps)) < loss0 / 10
            # The same model takes inputs of other sizes.
            @test size(first(model(randn(rng, Float32, 11, 7, 1, 3), ps, st))) == (1, 3)
        end
    end

    @testset "quire_mean and quire_second_dim_mean" begin
        @testset "forward pass rounds once ($P, $xs, dims=$dims)" for P in (P8, P16, P32),
                                                                      (xs, dims) in MEAN_CASES
            rng = Xoshiro(2)
            x = randposit(rng, P, xs...)
            y = quire_mean(x; dims)
            if dims isa Colon
                @test y isa P
            else
                @test y isa Array{P,length(xs)} && size(y) == size(mean(x; dims))
            end
            @test y == posit_dims_mean(P, x, dims)
        end

        @testset "a power of two group gives the mean rounded once ($P)" for P in (P8, P16, P32)
            rng = Xoshiro(3)
            x = randposit(rng, P, 5, 16, 3)
            @test quire_mean(x; dims=2) == round_to(P, mean(exact(x); dims=2))
        end

        @testset "quire_second_dim_mean ($P)" for P in (P8, P16, P32)
            rng = Xoshiro(4)
            token_sums(x) = dropdims(sum(exact(x); dims=2); dims=2)
            x = randposit(rng, P, 6, 9, 4)  # (embed, tokens, batch)
            y = quire_second_dim_mean(x)
            @test y isa Matrix{P} && size(y) == size(second_dim_mean(x)) == (6, 4)
            @test y == dropdims(quire_mean(x; dims=2); dims=2)
            @test y == round_to(P, token_sums(x) .* exact_reciprocal(P, 9))
            x4 = randposit(rng, P, 3, 5, 2, 2)  # only the second dimension is removed
            @test quire_second_dim_mean(x4) isa Array{P,3}
            @test quire_second_dim_mean(x4) == round_to(P, token_sums(x4) .* exact_reciprocal(P, 5))
        end

        @testset "agrees with second_dim_mean" begin
            rng = Xoshiro(5)
            x = randposit(rng, P32, 6, 9, 4)
            @test Float64.(quire_second_dim_mean(x)) ≈ second_dim_mean(Float64.(x)) rtol = 1e-7
        end

        @testset "quire result is more accurate than second_dim_mean in posit arithmetic" begin
            rng = Xoshiro(6)
            x = randposit(rng, P16, 64, 257, 4)  # 257 tokens: 256 patches and the class token
            exact_y = round_to(P16, second_dim_mean(exact(x)))
            qy, ly = quire_second_dim_mean(x), second_dim_mean(x)
            # 1 / P16(257) is not exactly 1 / 257, so a few entries differ from the exact mean
            # rounded once, but far fewer than when every addition of the sum rounds.
            @test count(qy .== exact_y) > 0.95 * length(exact_y)
            @test count(ly .== exact_y) < 0.6 * length(exact_y)
        end

        @testset "gradients round once ($xs, dims=$dims)" for (xs, dims) in MEAN_CASES
            rng = Xoshiro(7)
            x = randposit(rng, P16, xs...)
            C = dims isa Colon ? randposit(rng, P16, 1)[1] : randposit(rng, P16, size(mean(x; dims))...)
            # For loss = sum(C .* y), the cotangent of y is exactly C, and every entry of x gets
            # the cotangent of its mean divided by P(n), one division rounded once.
            gx = only(Zygote.gradient(x -> sum(C .* quire_mean(x; dims)), x))
            @test gx isa Array{P16,length(xs)}
            @test gx == round_to(P16, zero(exact(x)) .+ exact(C) ./ exact(P16(mean_length(x, dims))))
        end

        @testset "the gradient is the exact quotient, rounded once" begin
            rng = Xoshiro(12)
            x = randposit(rng, P16, 64, 197, 2)  # 197 tokens: 196 patches and the class token
            C = randposit(rng, P16, 64, 2)
            gx = only(Zygote.gradient(x -> sum(C .* quire_second_dim_mean(x)), x))
            @test gx == round_to(P16, zero(exact(x)) .+ reshape(exact(C), 64, 1, 2) ./ 197)
            # Multiplying by r = 1 / P16(197) instead would also carry the rounding of r.
            @test gx[:, 1, :] != round_to(P16, exact(C) .* exact_reciprocal(P16, 197))
        end

        @testset "gradients agree with Float64 second_dim_mean and mean" begin
            rng = Xoshiro(8)
            x = randposit(rng, P32, 6, 9, 4)
            loss(f, x) = sum(abs2, f(x))
            gx = only(Zygote.gradient(x -> loss(quire_second_dim_mean, x), x))
            rx = only(Zygote.gradient(x -> loss(second_dim_mean, x), Float64.(x)))
            @test Float64.(gx) ≈ rx rtol = 1e-6
            gx = only(Zygote.gradient(x -> quire_mean(x)^2, x))
            rx = only(Zygote.gradient(x -> mean(x)^2, Float64.(x)))
            @test Float64.(gx) ≈ rx rtol = 1e-6
        end

        @testset "NaR propagates through its group without stopping" begin
            rng = Xoshiro(9)
            x = randposit(rng, P16, 6, 9, 4)
            x[2, 5, 3] = P16(NaN)
            y = quire_second_dim_mean(x)
            @test isnan(y[2, 3]) && count(isnan, y) == 1
            # An empty group has mean 0 / 0, as with Statistics.mean.
            x0 = randposit(rng, P16, 3, 0, 2)
            @test size(quire_mean(x0; dims=2)) == (3, 1, 2)
            @test all(isnan, quire_mean(x0; dims=2)) && all(isnan, mean(x0; dims=2))
        end

        @testset "input checks" begin
            rng = Xoshiro(10)
            x = randposit(rng, P16, 5, 7, 3)
            @test_throws ArgumentError quire_mean(x; dims=0)
            @test_throws ArgumentError quire_mean(x; dims=(1, -1))
            @test_throws ArgumentError quire_mean(x; dims=1.0)
            @test_throws MethodError quire_mean(Float64.(x); dims=2)  # posit arrays only
            @test_throws MethodError quire_second_dim_mean(Float32.(x))
            v = randposit(rng, P16, 5)
            @test_throws ArgumentError quire_second_dim_mean(v)  # no second dimension to drop
            @test_throws ArgumentError second_dim_mean(v)        # as for second_dim_mean
            @test_throws DimensionMismatch QuireLayers.∇quire_mean(x, (5, 7, 3), (2,))
        end

        @testset "trains inside a Chain with QuireDense" begin
            rng = Xoshiro(11)
            model = Chain(
                QuireDense(3 => 8, tanh; posit=P32),
                WrappedFunction(quire_second_dim_mean),
                QuireDense(8 => 1; posit=P32),
            )
            ps, st = Lux.setup(rng, model)
            x = randn(rng, Float32, 3, 10, 16)  # (features, tokens, batch)
            # A linear function of the token means of the features.
            y = 0.2f0 .* second_dim_mean(x)[1:1, :] .- 0.1f0 .* second_dim_mean(x)[2:2, :]
            loss(ps) = sum(abs2, first(model(x, ps, st)) .- y) / length(y)
            opt = Optimisers.setup(Optimisers.Adam(0.01f0), ps)
            loss0 = Float64(loss(ps))
            for _ in 1:100
                g = only(Zygote.gradient(loss, ps))
                opt, ps = Optimisers.update(opt, ps, g)
            end
            @test ps.layer_2 == NamedTuple()
            @test Float64(loss(ps)) < loss0 / 10
            # The same model takes any number of tokens.
            @test size(first(model(randn(rng, Float32, 3, 7, 5), ps, st))) == (1, 5)
        end
    end

    @testset "QuireViPosEmbedding" begin
        nt = NamedTuple()

        @testset "construction" begin
            m = QuireViPosEmbedding(6, 5; posit=Posit{16,1})
            @test m isa QuireViPosEmbedding{P16}
            @test sprint(show, m) == "QuireViPosEmbedding(6, 5, posit=Posit{16,1})"
            @test QuireViPosEmbedding(6, 5) isa QuireViPosEmbedding{P32}  # default posit
            @test Lux.parameterlength(m) == 30
            @test Lux.statelength(m) == 0
            @test_throws Exception QuireViPosEmbedding(6, 5; posit=Posit{24,2})  # no quire
        end

        @testset "initial parameters match ViPosEmbedding up to rounding ($P)" for P in (P8, P16, P32)
            for init in (randn32, zeros32, (rng, dims...) -> rand(rng, Float64, dims...))
                ps, st = Lux.setup(Xoshiro(1), QuireViPosEmbedding(6, 5; posit=P, init))
                rps, rst = Lux.setup(Xoshiro(1), ViPosEmbedding(6, 5; init))
                @test ps.vectors isa Matrix{P} && ps.vectors == P.(rps.vectors)
                @test st == rst == nt
            end
        end

        @testset "forward pass: the exact sum, rounded once ($P, $xs)" for P in (P8, P16, P32),
                                                                         xs in POS_CASES
            rng = Xoshiro(2)
            m, ref = QuireViPosEmbedding(6, 5; posit=P), ViPosEmbedding(6, 5)
            ps = (; vectors=randposit(rng, P, 6, 5))
            x = randposit(rng, P, xs...)
            y, st_out = m(x, ps, nt)
            @test y isa Array{P,length(xs)} && size(y) == xs
            @test st_out === nt
            @test y == round_to(P, exact_apply(ref, x, ps, nt))
            @test y == first(ref(x, ps, nt))  # one posit addition per entry, as ViPosEmbedding
        end

        @testset "gradients: the batch sum is one quire accumulation ($xs)" for xs in POS_CASES
            rng = Xoshiro(3)
            m, ref = QuireViPosEmbedding(6, 5; posit=P16), ViPosEmbedding(6, 5)
            ps = (; vectors=randposit(rng, P16, 6, 5))
            x, C = randposit(rng, P16, xs...), randposit(rng, P16, xs...)
            # For loss = sum(C .* y), the cotangent of y is exactly C.
            gx, gps = Zygote.gradient((x, ps) -> sum(C .* first(m(x, ps, nt))), x, ps)
            rx, rps = Zygote.gradient((x, ps) -> sum(exact(C) .* first(ref(x, ps, nt))),
                exact(x), map(exact, ps))
            @test gx == C
            @test gps.vectors isa Matrix{P16}
            @test gps.vectors == round_to(P16, rps.vectors)
        end

        @testset "quire gradient is more accurate than ViPosEmbedding in posit arithmetic" begin
            rng = Xoshiro(4)
            m, ref = QuireViPosEmbedding(64, 17; posit=P16), ViPosEmbedding(64, 17)
            ps = (; vectors=randposit(rng, P16, 64, 17))
            x, C = randposit(rng, P16, 64, 17, 128), randposit(rng, P16, 64, 17, 128)
            loss(layer, ps) = sum(C .* first(layer(x, ps, nt)))
            gv = only(Zygote.gradient(ps -> loss(m, ps), ps)).vectors
            lv = only(Zygote.gradient(ps -> loss(ref, ps), ps)).vectors
            exact_v = round_to(P16, dropdims(sum(exact(C); dims=3); dims=3))
            @test gv == exact_v
            @test count(lv .== exact_v) < 0.5 * length(exact_v)  # Zygote sums in posits
        end

        @testset "Float32 inputs and parameters get Float32 gradients" begin
            rng = Xoshiro(5)
            m = QuireViPosEmbedding(6, 5; posit=P16)
            x = randn(rng, Float32, 6, 5, 3)
            ps = (; vectors=randn(rng, Float32, 6, 5))
            y, _ = m(x, ps, nt)
            @test y isa Array{P16,3}
            @test y == first(m(P16.(x), (; vectors=P16.(ps.vectors)), nt))  # rounded first
            gx, gps = Zygote.gradient((x, ps) -> sum(first(m(x, ps, nt))), x, ps)
            @test gx isa AbstractArray{Float32,3} && gx == ones(Float32, 6, 5, 3)
            @test gps.vectors isa Matrix{Float32} && gps.vectors == fill(3.0f0, 6, 5)
        end

        @testset "quire_add broadcasts as .+ does" begin
            rng = Xoshiro(6)
            a, b = randposit(rng, P16, 3, 1, 4), randposit(rng, P16, 1, 5)
            y = quire_add(a, b)
            @test y isa Array{P16,3} && size(y) == (3, 5, 4) && y == a .+ b
            @test quire_add(b, a) == y
            C = randposit(rng, P16, 3, 5, 4)
            ga, gb = Zygote.gradient((a, b) -> sum(C .* quire_add(a, b)), a, b)
            @test ga == round_to(P16, sum(exact(C); dims=2))
            @test gb == round_to(P16, dropdims(sum(exact(C); dims=(1, 3)); dims=3))
            @test_throws DimensionMismatch quire_add(a, randposit(rng, P16, 2, 5))
            @test_throws DimensionMismatch QuireLayers.quire_sum_to_size(C, (2, 5))
            @test_throws MethodError quire_add(a, P32.(b))  # one element type
            @test_throws MethodError quire_add(Float64.(a), Float64.(b))  # posit arrays only
        end

        @testset "NaR propagates without stopping" begin
            rng = Xoshiro(7)
            m = QuireViPosEmbedding(6, 5; posit=P16)
            ps = (; vectors=randposit(rng, P16, 6, 5))
            x = randposit(rng, P16, 6, 5, 3)
            xn = copy(x)
            xn[2, 4, 3] = P16(NaN)
            y = first(m(xn, ps, nt))
            @test isnan(y[2, 4, 3]) && count(isnan, y) == 1
            # A NaR cotangent in one sample reaches only its entry of the vectors' gradient.
            C = randposit(rng, P16, 6, 5, 3)
            C[1, 2, 2] = P16(NaN)
            gv = only(Zygote.gradient(ps -> sum(C .* first(m(x, ps, nt))), ps)).vectors
            @test isnan(gv[1, 2]) && count(isnan, gv) == 1
        end

        @testset "trains inside a Chain with QuireDense" begin
            rng = Xoshiro(8)
            model = Chain(
                QuireViPosEmbedding(4, 6; posit=P32),
                FlattenLayer(),
                QuireDense(24 => 1; posit=P32),
            )
            ps, st = Lux.setup(rng, model)
            v0 = copy(ps.layer_1.vectors)
            x = randn(rng, Float32, 4, 6, 32)  # (embed, tokens, batch)
            w = randn(rng, Float32, 1, 24) ./ 4
            y = w * reshape(x, 24, :) .+ 0.5f0
            loss(ps) = sum(abs2, first(model(x, ps, st)) .- y) / length(y)
            opt = Optimisers.setup(Optimisers.Adam(0.01f0), ps)
            loss0 = Float64(loss(ps))
            for _ in 1:100
                g = only(Zygote.gradient(loss, ps))
                opt, ps = Optimisers.update(opt, ps, g)
            end
            @test ps.layer_1.vectors isa Matrix{P32} && ps.layer_1.vectors != v0
            @test Float64(loss(ps)) < loss0 / 10
        end
    end

    @testset "QuireClassTokens" begin
        nt = NamedTuple()
        # Input sizes for a class token of length 6, and the output sizes.
        CASES = [
            ((6, 5, 3), (6, 6, 3)),   # (embed, tokens, batch)
            ((6, 5, 1), (6, 6, 1)),   # a batch of one
            ((4, 3), (10, 3)),        # 2D: the token is appended to the first dimension
        ]

        @testset "construction" begin
            m = QuireClassTokens(6; posit=Posit{16,1})
            @test m isa QuireClassTokens{P16}
            @test sprint(show, m) == "QuireClassTokens(6, posit=Posit{16,1})"
            @test QuireClassTokens(6) isa QuireClassTokens{P32}  # default posit
            @test Lux.parameterlength(m) == 6
            @test Lux.statelength(m) == 0
            @test_throws Exception QuireClassTokens(6; posit=Posit{24,2})  # no quire
        end

        @testset "initial parameters match ClassTokens up to rounding ($P)" for P in (P8, P16, P32)
            for init in (zeros32, randn32, (rng, dims...) -> rand(rng, Float64, dims...))
                ps, st = Lux.setup(Xoshiro(1), QuireClassTokens(6; posit=P, init))
                rps, rst = Lux.setup(Xoshiro(1), ClassTokens(6; init))
                @test ps.token isa Vector{P} && ps.token == P.(rps.token)
                @test st == rst == nt
            end
        end

        @testset "forward pass: the token appended to every sample ($P, $xs)" for P in (P8, P16, P32),
                                                                                (xs, ys) in CASES
            rng = Xoshiro(2)
            m, ref = QuireClassTokens(6; posit=P), ClassTokens(6)
            ps = (; token=randposit(rng, P, 6))
            x = randposit(rng, P, xs...)
            y, st_out = m(x, ps, nt)
            @test y isa Array{P,length(xs)} && size(y) == ys
            @test st_out === nt
            @test y == first(ref(x, ps, nt))  # no rounding: ClassTokens multiplies by one
        end

        @testset "the token comes last, after the patches ($P)" for P in (P8, P16, P32)
            rng = Xoshiro(3)
            m = QuireClassTokens(6; posit=P)
            ps = (; token=randposit(rng, P, 6))
            x = randposit(rng, P, 6, 5, 3)
            y = first(m(x, ps, nt))
            @test y[:, 1:5, :] == x
            @test all(b -> y[:, 6, b] == ps.token, 1:3)
        end

        @testset "gradients: the batch sum is one quire accumulation ($xs)" for (xs, ys) in CASES
            rng = Xoshiro(4)
            m, ref = QuireClassTokens(6; posit=P16), ClassTokens(6)
            ps = (; token=randposit(rng, P16, 6))
            x, C = randposit(rng, P16, xs...), randposit(rng, P16, ys...)
            # For loss = sum(C .* y), the cotangent of y is exactly C.
            gx, gps = Zygote.gradient((x, ps) -> sum(C .* first(m(x, ps, nt))), x, ps)
            rx, rps = Zygote.gradient((x, ps) -> sum(exact(C) .* first(ref(x, ps, nt))),
                exact(x), map(exact, ps))
            @test gx == round_to(P16, rx)  # the cotangent of the patches, unchanged
            @test gps.token isa Vector{P16}
            @test gps.token == round_to(P16, rps.token)
        end

        @testset "quire gradient is more accurate than ClassTokens in posit arithmetic" begin
            rng = Xoshiro(5)
            m, ref = QuireClassTokens(64; posit=P16), ClassTokens(64)
            ps = (; token=randposit(rng, P16, 64))
            x, C = randposit(rng, P16, 64, 16, 128), randposit(rng, P16, 64, 17, 128)
            loss(layer, ps) = sum(C .* first(layer(x, ps, nt)))
            gt = only(Zygote.gradient(ps -> loss(m, ps), ps)).token
            lt = only(Zygote.gradient(ps -> loss(ref, ps), ps)).token
            exact_t = round_to(P16, vec(sum(exact(C[:, 17, :]); dims=2)))
            @test gt == exact_t
            @test count(lt .== exact_t) < 0.5 * length(exact_t)  # Zygote sums in posits
        end

        @testset "Float32 inputs and parameters get Float32 gradients" begin
            rng = Xoshiro(6)
            m = QuireClassTokens(6; posit=P16)
            x = randn(rng, Float32, 6, 5, 3)
            ps = (; token=randn(rng, Float32, 6))
            y, _ = m(x, ps, nt)
            @test y isa Array{P16,3}
            @test y == first(m(P16.(x), (; token=P16.(ps.token)), nt))  # rounded first
            gx, gps = Zygote.gradient((x, ps) -> sum(first(m(x, ps, nt))), x, ps)
            @test gx isa AbstractArray{Float32,3} && gx == ones(Float32, 6, 5, 3)
            @test gps.token isa Vector{Float32} && gps.token == fill(3.0f0, 6)
        end

        @testset "NaR propagates without stopping" begin
            rng = Xoshiro(7)
            m = QuireClassTokens(6; posit=P16)
            x = randposit(rng, P16, 6, 5, 3)
            token = randposit(rng, P16, 6)
            tn = copy(token)
            tn[2] = P16(NaN)
            y = first(m(x, (; token=tn), nt))
            @test all(isnan, y[2, 6, :]) && count(isnan, y) == 3  # in every sample's copy
            # A NaR cotangent in one sample's copy reaches only its entry of the token's gradient.
            C = randposit(rng, P16, 6, 6, 3)
            C[4, 6, 2] = P16(NaN)
            gt = only(Zygote.gradient(ps -> sum(C .* first(m(x, ps, nt))), (; token))).token
            @test isnan(gt[4]) && count(isnan, gt) == 1
        end

        @testset "input checks" begin
            rng = Xoshiro(8)
            m, ref = QuireClassTokens(6; posit=P16), ClassTokens(6)
            ps = (; token=randposit(rng, P16, 6))
            x = randposit(rng, P16, 5, 5, 3)  # embedding of length 5, token of length 6
            @test_throws DimensionMismatch m(x, ps, nt)
            @test_throws DimensionMismatch ref(x, ps, nt)  # as for ClassTokens
            a = randposit(rng, P16, 3, 1)
            @test QuireLayers.broadcast_to(a, (3, 4)) == a .* ones(P16, 3, 4)
            @test_throws DimensionMismatch QuireLayers.broadcast_to(a, (2, 4))
        end

        @testset "trains with QuireViPosEmbedding and QuireDense, as in the ViT" begin
            rng = Xoshiro(9)
            model = Chain(
                QuireClassTokens(4; posit=P32),
                QuireViPosEmbedding(4, 7; posit=P32),  # 6 patches and the class token
                FlattenLayer(),
                QuireDense(28 => 1; posit=P32),
            )
            ps, st = Lux.setup(rng, model)
            @test ps.layer_1.token == zeros(P32, 4)
            x = randn(rng, Float32, 4, 6, 32)  # (embed, patches, batch)
            w = randn(rng, Float32, 1, 24) ./ 4
            y = w * reshape(x, 24, :) .+ 0.5f0
            loss(ps) = sum(abs2, first(model(x, ps, st)) .- y) / length(y)
            opt = Optimisers.setup(Optimisers.Adam(0.01f0), ps)
            loss0 = Float64(loss(ps))
            for _ in 1:100
                g = only(Zygote.gradient(loss, ps))
                opt, ps = Optimisers.update(opt, ps, g)
            end
            @test ps.layer_1.token isa Vector{P32} && ps.layer_1.token != zeros(P32, 4)
            @test Float64(loss(ps)) < loss0 / 10
        end
    end

    @testset "QuireBatchNorm" begin
        CONFIGS = ((;), (; affine=false), (; track_stats=false), (; affine=false, track_stats=false))

        @testset "construction" begin
            b = QuireBatchNorm(3, relu; posit=Posit{16,1})
            @test b isa QuireBatchNorm{P16}
            @test sprint(show, b) ==
                "QuireBatchNorm(3, relu, affine=true, track_stats=true, posit=Posit{16,1})"
            @test QuireBatchNorm(3) isa QuireBatchNorm{P32}  # default posit
            for kw in CONFIGS
                qb, lb = QuireBatchNorm(4, tanh; posit=P16, kw...), BatchNorm(4, tanh; kw...)
                @test sprint(show, qb) == "Quire" * chop(sprint(show, lb)) * ", posit=Posit{16,1})"
                @test Lux.parameterlength(qb) == Lux.parameterlength(lb)
                @test Lux.statelength(qb) == Lux.statelength(lb)
            end
            @test_throws Exception QuireBatchNorm(3; posit=Posit{24,2})  # no quire for (24, 2)
        end

        @testset "initial parameters and states match BatchNorm up to rounding ($P)" for P in (P8, P16, P32)
            kw = (; init_scale=Lux.randn32, init_bias=Lux.rand32)
            ps_q, st_q = Lux.setup(Xoshiro(1), QuireBatchNorm(5; posit=P, kw...))
            ps_l, st_l = Lux.setup(Xoshiro(1), BatchNorm(5; kw...))
            @test ps_q.scale isa Vector{P} && ps_q.scale == P.(ps_l.scale)
            @test ps_q.bias isa Vector{P} && ps_q.bias == P.(ps_l.bias)
            @test st_q.running_mean isa Vector{P} && st_q.running_mean == zeros(P, 5)
            @test st_q.running_var isa Vector{P} && st_q.running_var == ones(P, 5)
            @test st_q.training === st_l.training === Val(true)
            @test Lux.setup(Xoshiro(1), QuireBatchNorm(5; affine=false, track_stats=false)) ==
                (NamedTuple(), (; training=Val(true)))
        end

        @testset "training: every sum is one quire accumulation ($P, $xs)" for P in (P8, P16, P32),
                                                                                xs in BN_CASES
            rng = Xoshiro(2)
            ps, st, x = batchnorm_setup(rng, P, xs)
            qb = QuireBatchNorm(xs[end - 1]; posit=P)
            y, st_out = qb(x, ps, st)
            y_ref, μ, σ² = reference_batchnorm(P, x, ps.scale, ps.bias, P(1.0f-5))
            @test y isa Array{P,length(xs)} && y == y_ref
            n = length(x) ÷ xs[end - 1]
            rμ, rσ² = reference_running_statistics(P, st.running_mean, st.running_var, μ, σ², 0.1f0, n)
            @test st_out.running_mean == rμ && st_out.running_var == rσ²
            @test st_out.training === Val(true)
            @test Lux.outputsize(qb, x, rng) == size(x)[1:(end - 1)]
        end

        @testset "the batch mean is the exact sum times 1 / P(n), rounded once ($P)" for P in (P8, P16, P32)
            rng = Xoshiro(3)
            ps, st, x = batchnorm_setup(rng, P, (5, 4, 3, 2))
            # With momentum 1 the new running mean is round(0 * running_mean + 1 * μ) = μ.
            _, st_out = QuireBatchNorm(3; posit=P, momentum=1)(x, ps, st)
            sums = vec(sum(exact(x); dims=(1, 2, 4)))
            @test st_out.running_mean == round_to(P, sums .* exact_reciprocal(P, 40))
        end

        @testset "test mode uses the running statistics ($P, $xs)" for P in (P8, P16, P32),
                                                                       xs in BN_CASES
            rng = Xoshiro(4)
            ps, st, x = batchnorm_setup(rng, P, xs)
            st = Lux.testmode(st)
            y, st_out = QuireBatchNorm(xs[end - 1]; posit=P)(x, ps, st)
            stats = (st.running_mean, st.running_var)
            @test y == first(reference_batchnorm(P, x, ps.scale, ps.bias, P(1.0f-5); stats))
            @test st_out === st
            # Without tracked statistics, test mode normalises with the batch statistics.
            qb = QuireBatchNorm(xs[end - 1]; posit=P, track_stats=false)
            st_nt = (; training=Val(false))
            @test first(qb(x, ps, st_nt)) == first(reference_batchnorm(P, x, ps.scale, ps.bias, P(1.0f-5)))
            @test last(qb(x, ps, st_nt)) === st_nt
        end

        @testset "agrees with BatchNorm ($kw)" for kw in CONFIGS
            rng = Xoshiro(5)
            qb, lb = QuireBatchNorm(3, tanh; posit=P32, kw...), BatchNorm(3, tanh; kw...)
            ps, st = Lux.setup(rng, qb)
            x = P32.(randn(rng, 5, 4, 3, 6) ./ 2 .+ 0.3)
            C = P32.(randn(rng, size(x)...))
            for _ in 1:2  # a training step, then test mode with the statistics it tracked
                y, st_q = qb(x, ps, st)
                y_l, st_l = lb(exact(x), map(exact, ps), exact_state(st))
                @test Float64.(y) ≈ Float64.(y_l) rtol = 1e-7
                if haskey(st, :running_mean)
                    @test Float64.(st_q.running_mean) ≈ Float64.(st_l.running_mean) rtol = 1e-7
                    @test Float64.(st_q.running_var) ≈ Float64.(st_l.running_var) rtol = 1e-7
                end
                gx, gps = Zygote.gradient((x, ps) -> sum(C .* first(qb(x, ps, st))), x, ps)
                rx, rps = Zygote.gradient(
                    (x, ps) -> sum(Float64.(C) .* first(lb(x, ps, map(v -> v isa AbstractArray ? Float64.(v) : v, st)))),
                    Float64.(x), map(p -> Float64.(p), ps),
                )
                @test gx isa Array{P32,4}
                @test Float64.(gx) ≈ rx rtol = 1e-6
                if haskey(ps, :scale)
                    @test Float64.(gps.scale) ≈ rps.scale rtol = 1e-6
                    @test Float64.(gps.bias) ≈ rps.bias rtol = 1e-6
                end
                st = Lux.testmode(st_q)
            end
        end

        @testset "quire result is more accurate than BatchNorm in posit arithmetic" begin
            rng = Xoshiro(6)
            lb = BatchNorm(4)
            ps, st = Lux.setup(rng, QuireBatchNorm(4; posit=P16))
            x = P16.(randn(rng, 16, 16, 4, 16) ./ 2 .+ 0.5)  # 4096 entries per channel
            y_exact = first(lb(exact(x), map(exact, ps), exact_state(st)))
            err(y) = Float64(sqrt(sum(abs2, exact(y) .- y_exact) / sum(abs2, y_exact)))
            y_quire = first(QuireBatchNorm(4; posit=P16)(x, ps, st))
            y_posit = first(lb(x, ps, st))  # BatchNorm with posit inputs rounds per op
            @test err(y_quire) < 0.01
            @test err(y_quire) < err(y_posit) / 100
        end

        @testset "activation, affine=false and input types" begin
            rng = Xoshiro(7)
            ps, st, x = batchnorm_setup(rng, P16, (4, 3, 2, 5))
            y = first(QuireBatchNorm(2, relu; posit=P16)(x, ps, st))
            @test y == relu.(first(QuireBatchNorm(2; posit=P16)(x, ps, st)))
            @test all(>=(zero(P16)), y)
            nb = QuireBatchNorm(2; posit=P16, affine=false)
            @test first(nb(x, NamedTuple(), st)) == first(reference_batchnorm(P16, x, nothing, nothing, P16(1.0f-5)))
            x32 = Float32.(x) .+ 1.0f-4 .* randn(rng, Float32, size(x)...)
            @test first(nb(x32, NamedTuple(), st)) == first(nb(P16.(x32), NamedTuple(), st))  # rounded first
            ps32 = map(p -> Float32.(p), ps)
            @test first(QuireBatchNorm(2; posit=P16)(x, ps32, st)) == first(QuireBatchNorm(2; posit=P16)(x, ps, st))
        end

        @testset "input checks" begin
            ps, st, x = batchnorm_setup(Xoshiro(8), P16, (4, 3, 2, 5))
            qb = QuireBatchNorm(2; posit=P16)
            @test_throws ArgumentError qb(x[:, :, :, 1:1], ps, st)  # batch of 1 in training
            @test size(first(qb(x[:, :, :, 1:1], ps, Lux.testmode(st)))) == (4, 3, 2, 1)
            @test_throws DimensionMismatch qb(randposit(Xoshiro(8), P16, 4, 3, 3, 5), ps, st)
            @test_throws DimensionMismatch QuireBatchNorm(2; posit=P16)(P16[1, 2], ps, st)
        end

        @testset "quire_batchnorm" begin
            ps, st, x = batchnorm_setup(Xoshiro(9), P16, (4, 3, 2, 5))
            γ, β, rμ, rσ² = ps.scale, ps.bias, st.running_mean, st.running_var
            y, stats = quire_batchnorm(x, γ, β, rμ, rσ², true)
            @test y == first(QuireBatchNorm(2; posit=P16)(x, ps, st))
            for training in (Val(true), Lux.True())
                @test quire_batchnorm(x, γ, β, rμ, rσ², training) == (y, stats)
            end
            @test quire_batchnorm(x, γ, β, rμ, rσ², false) ==
                quire_batchnorm(x, γ, β, rμ, rσ², Val(false))
            @test quire_batchnorm(x, γ, β, rμ, rσ², false)[2] == (; running_mean=rμ, running_var=rσ²)
            @test quire_batchnorm(x, γ, β, nothing, nothing, false) ==
                (y, (; running_mean=nothing, running_var=nothing))
            @test_throws DimensionMismatch quire_batchnorm(x, P16[1, 2, 3], β, rμ, rσ², true)
            @test_throws ArgumentError quire_batchnorm(x, γ, β, rμ, nothing, true)
        end

        @testset "gradients: every entry is one quire accumulation ($xs)" for xs in BN_CASES
            rng = Xoshiro(10)
            ps, st, x = batchnorm_setup(rng, P16, xs)
            qb = QuireBatchNorm(xs[end - 1]; posit=P16)
            C = randposit(rng, P16, xs...)
            ε = P16(1.0f-5)
            for st in (st, Lux.testmode(st))
                stats = st.training isa Val{true} ? nothing : (st.running_mean, st.running_var)
                # For loss = sum(C .* y), the cotangent of y is exactly C.
                gx, gps = Zygote.gradient((x, ps) -> sum(C .* first(qb(x, ps, st))), x, ps)
                rx, rscale, rbias = reference_batchnorm_gradients(P16, x, ps.scale, ε, C; stats)
                @test gx isa Array{P16,length(xs)} && gx == rx
                @test gps.scale == rscale && gps.bias == rbias
            end
            nb = QuireBatchNorm(xs[end - 1]; posit=P16, affine=false)
            gx = only(Zygote.gradient(x -> sum(C .* first(nb(x, NamedTuple(), st))), x))
            @test gx == first(reference_batchnorm_gradients(P16, x, nothing, ε, C))
        end

        @testset "Float32 inputs and parameters get Float32 gradients" begin
            rng = Xoshiro(11)
            qb = QuireBatchNorm(2, relu; posit=P16)
            ps, st = Lux.setup(rng, qb)
            ps32 = map(p -> Float32.(p), ps)
            x = randn(rng, Float32, 3, 3, 2, 4)
            gx, gps = Zygote.gradient((x, ps) -> sum(first(qb(x, ps, st))), x, ps32)
            @test gx isa Array{Float32,4}
            @test gps.scale isa Vector{Float32} && gps.bias isa Vector{Float32}
        end

        @testset "NaR propagates through its channel without stopping" begin
            ps, st, x = batchnorm_setup(Xoshiro(12), P16, (4, 3, 2, 5))
            x[1, 1, 2, 1] = P16(NaN)
            y, st_out = QuireBatchNorm(2; posit=P16)(x, ps, st)
            @test all(isnan, y[:, :, 2, :]) && !any(isnan, y[:, :, 1, :])
            @test isnan(st_out.running_mean[2]) && !isnan(st_out.running_mean[1])
        end

        @testset "trains inside a Chain with QuireConv and QuireDense" begin
            rng = Xoshiro(13)
            model = Chain(
                QuireConv((3, 3), 1 => 4; posit=P32),
                QuireBatchNorm(4, tanh; posit=P32),
                FlattenLayer(),
                QuireDense(64 => 1; posit=P32),
            )
            ps, st = Lux.setup(rng, model)
            x = randn(rng, Float32, 6, 6, 1, 16)
            y = reshape(sum(x; dims=(1, 2, 3)) .* 0.1f0, 1, :)
            loss(ps, st) = sum(abs2, first(model(x, ps, st)) .- y) / length(y)
            opt = Optimisers.setup(Optimisers.Adam(0.01f0), ps)
            loss0 = Float64(loss(ps, st))
            for _ in 1:100
                g = only(Zygote.gradient(ps -> loss(ps, st), ps))
                opt, ps = Optimisers.update(opt, ps, g)
                st = last(model(x, ps, st))  # the running statistics after this step
            end
            @test eltype(ps.layer_2.scale) === P32 && eltype(st.layer_2.running_mean) === P32
            @test st.layer_2.running_mean != zeros(P32, 4)
            @test Float64(loss(ps, st)) < loss0 / 10
            st_test = Lux.testmode(st)
            @test Float64(loss(ps, st_test)) < loss0 / 2  # with the tracked statistics
        end
    end

    @testset "QuireLayerNorm" begin
        # (shape, keywords, input size) for comparisons with LayerNorm.
        CONFIGS = [
            ((5, 1), (; dims=1), (5, 4, 3)),
            (5, (;), (5, 6)),
            ((4, 3), (; dims=(1, 2)), (4, 3, 2)),
            ((5, 1), (; dims=1, affine=false), (5, 4, 3)),
            ((4,), (; dims=nothing), (4, 5, 2)),
            ((5, 1), (; affine=false), (5, 4, 3)),
        ]
        ε16 = P16(1.0f-5)

        @testset "construction" begin
            l = QuireLayerNorm((3, 1), relu; dims=1, posit=Posit{16,1})
            @test l isa QuireLayerNorm{P16}
            @test sprint(show, l) == "QuireLayerNorm((3, 1), relu, affine=true, dims=1, posit=Posit{16,1})"
            @test QuireLayerNorm((3, 1)) isa QuireLayerNorm{P32}  # default posit
            for (shape, kw, _) in CONFIGS
                ql, ll = QuireLayerNorm(shape, tanh; posit=P16, kw...), LayerNorm(shape, tanh; kw...)
                @test sprint(show, ql) == "Quire" * chop(sprint(show, ll)) * ", posit=Posit{16,1})"
                @test Lux.parameterlength(ql) == Lux.parameterlength(ll)
                @test Lux.statelength(ql) == Lux.statelength(ll) == 0
            end
            @test_throws Exception QuireLayerNorm((3, 1); posit=Posit{24,2})  # no quire for (24, 2)
        end

        @testset "initial parameters match LayerNorm up to rounding ($P)" for P in (P8, P16, P32)
            kw = (; init_scale=Lux.randn32, init_bias=Lux.rand32)
            ps_q, st_q = Lux.setup(Xoshiro(1), QuireLayerNorm((5, 1); posit=P, kw...))
            ps_l, st_l = Lux.setup(Xoshiro(1), LayerNorm((5, 1); kw...))
            @test ps_q.scale isa Array{P,3} && ps_q.scale == P.(ps_l.scale)
            @test ps_q.bias isa Array{P,3} && ps_q.bias == P.(ps_l.bias)
            @test st_q == st_l == NamedTuple()
            @test size(Lux.setup(Xoshiro(1), QuireLayerNorm(5; posit=P))[1].scale) == (5, 1)
            @test Lux.setup(Xoshiro(1), QuireLayerNorm((5, 1); affine=false)) ==
                (NamedTuple(), NamedTuple())
        end

        @testset "every sum is one quire accumulation ($P, $shape, dims=$dims)" for P in (P8, P16, P32),
                                                                                    (shape, dims, xs) in LN_CASES
            rng = Xoshiro(2)
            ps, st, x = layernorm_setup(rng, P, shape, xs)
            ql = QuireLayerNorm(shape; posit=P, dims)
            y, st_out = ql(x, ps, st)
            R = reduced_dims(length(xs), ndims(ps.scale), dims)
            @test y isa Array{P,length(xs)} && y == first(reference_layernorm(P, x, ps.scale, ps.bias, P(1.0f-5), R))
            @test st_out === st
            @test Lux.outputsize(ql, x, rng) == size(x)[1:(end - 1)]
            nl = QuireLayerNorm(shape; posit=P, dims, affine=false)
            if dims === nothing
                @test_throws ArgumentError nl(x, NamedTuple(), st)  # LuxLib needs dims or a scale
            else
                @test first(nl(x, NamedTuple(), st)) == first(reference_layernorm(P, x, nothing, nothing, P(1.0f-5), R))
            end
        end

        @testset "agrees with LayerNorm ($shape, $kw)" for (shape, kw, xs) in CONFIGS
            rng = Xoshiro(5)
            init = get(kw, :affine, true) ? (; init_scale=Lux.randn32, init_bias=Lux.rand32) : (;)
            ql = QuireLayerNorm(shape, tanh; posit=P32, kw..., init...)
            ll = LayerNorm(shape, tanh; kw..., init...)
            ps, st = Lux.setup(rng, ql)
            x = P32.(randn(rng, xs...) ./ 2 .+ 0.3)
            C = P32.(randn(rng, xs...))
            @test Float64.(first(ql(x, ps, st))) ≈ Float64.(first(ll(exact(x), map(exact, ps), st))) rtol = 1e-7
            gx, gps = Zygote.gradient((x, ps) -> sum(C .* first(ql(x, ps, st))), x, ps)
            rx, rps = Zygote.gradient(
                (x, ps) -> sum(Float64.(C) .* first(ll(x, ps, st))), Float64.(x), map(p -> Float64.(p), ps)
            )
            @test gx isa Array{P32,length(xs)}
            @test Float64.(gx) ≈ rx rtol = 1e-6
            if haskey(ps, :scale)
                @test Float64.(gps.scale) ≈ rps.scale rtol = 1e-6
                @test Float64.(gps.bias) ≈ rps.bias rtol = 1e-6
            end
        end

        @testset "quire result is more accurate than LayerNorm in posit arithmetic" begin
            rng = Xoshiro(6)
            kw = (; dims=1, init_scale=Lux.randn32, init_bias=Lux.rand32)
            ql, ll = QuireLayerNorm((1024, 1); posit=P16, kw...), LayerNorm((1024, 1); kw...)
            ps, st = Lux.setup(rng, ql)
            x = P16.(randn(rng, 1024, 4, 4) ./ 2 .+ 0.5)  # 1024 entries per group
            y_exact = first(ll(exact(x), map(exact, ps), st))
            err(y) = Float64(sqrt(sum(abs2, exact(y) .- y_exact) / sum(abs2, y_exact)))
            y_quire = first(ql(x, ps, st))
            y_posit = first(ll(x, ps, st))  # LayerNorm with posit inputs rounds per op
            @test err(y_quire) < 0.001
            @test err(y_quire) < err(y_posit) / 20
        end

        @testset "activation, affine=false and input types" begin
            rng = Xoshiro(7)
            ps, st, x = layernorm_setup(rng, P16, (4, 1), (4, 3, 5))
            l = QuireLayerNorm((4, 1); posit=P16, dims=1)
            y = first(QuireLayerNorm((4, 1), relu; posit=P16, dims=1)(x, ps, st))
            @test y == relu.(first(l(x, ps, st)))
            @test all(>=(zero(P16)), y)
            x32 = Float32.(x) .+ 1.0f-4 .* randn(rng, Float32, size(x)...)
            @test first(l(x32, ps, st)) == first(l(P16.(x32), ps, st))  # rounded first
            ps32 = map(p -> Float32.(p), ps)
            @test first(l(x, ps32, st)) == first(l(x, ps, st))
        end

        @testset "input checks" begin
            ps, st, x = layernorm_setup(Xoshiro(8), P16, (4, 1), (4, 3, 5))
            @test_throws DimensionMismatch QuireLayerNorm((4, 1); posit=P16, dims=1)(x[1:3, :, :], ps, st)
            @test_throws DimensionMismatch QuireLayerNorm((4, 1); posit=P16, dims=1)(x[:, :, 1], ps, st)
            @test_throws ArgumentError QuireLayerNorm((4, 1); posit=P16, dims=4)(x, ps, st)
            @test_throws DimensionMismatch QuireLayerNorm((4, 1); posit=P16, dims=nothing)(x, ps, st)
            # The scale may be constant along a dimension of x, as in LayerNorm.
            @test size(first(QuireLayerNorm((1, 3); posit=P16, dims=1)(x, layernorm_setup(Xoshiro(8), P16, (1, 3), (4, 3, 5))[1], st))) ==
                size(x)
        end

        @testset "quire_layernorm" begin
            ps, _, x = layernorm_setup(Xoshiro(9), P16, (4, 1), (4, 3, 5))
            γ, β = ps.scale, ps.bias
            @test quire_layernorm(x, γ, β, 1) == first(QuireLayerNorm((4, 1); posit=P16, dims=1)(x, ps, NamedTuple()))
            @test quire_layernorm(x, γ, β) == quire_layernorm(x, γ, β, 1:2, 1.0f-5)  # LuxLib's default dims
            @test quire_layernorm(x, γ, β, (1, 1)) == quire_layernorm(x, γ, β, 1)    # repeated dims count once
            @test quire_layernorm(x, nothing, nothing, :) ==
                first(reference_layernorm(P16, x, nothing, nothing, ε16, (1, 2, 3)))
            @test quire_layernorm(x, vec(γ), vec(β), nothing) ==  # dims = 1:(3 - 1)
                first(reference_layernorm(P16, x, vec(γ), vec(β), ε16, (1, 2)))
            @test_throws ArgumentError quire_layernorm(x, γ, nothing, 1)
            @test_throws ArgumentError quire_layernorm(x, nothing, nothing, nothing)
            @test_throws DimensionMismatch quire_layernorm(x, vec(γ), vec(β), 1)  # needs 3 dims
        end

        @testset "gradients: every entry is one quire accumulation ($shape, dims=$dims)" for (shape, dims, xs) in LN_CASES
            rng = Xoshiro(10)
            ps, st, x = layernorm_setup(rng, P16, shape, xs)
            ql = QuireLayerNorm(shape; posit=P16, dims)
            C = randposit(rng, P16, xs...)
            R = reduced_dims(length(xs), ndims(ps.scale), dims)
            # For loss = sum(C .* y), the cotangent of y is exactly C.
            gx, gps = Zygote.gradient((x, ps) -> sum(C .* first(ql(x, ps, st))), x, ps)
            rx, rscale, rbias = reference_layernorm_gradients(P16, x, ps.scale, ε16, C, R)
            @test gx isa Array{P16,length(xs)} && gx == rx
            @test gps.scale == rscale && gps.bias == rbias
            if dims !== nothing  # without a scale, dims=nothing is an error
                nl = QuireLayerNorm(shape; posit=P16, dims, affine=false)
                gx = only(Zygote.gradient(x -> sum(C .* first(nl(x, NamedTuple(), st))), x))
                @test gx == first(reference_layernorm_gradients(P16, x, nothing, ε16, C, R))
            end
        end

        @testset "gradients: the mean of Δy * scale is a mean of products" begin
            # Its exact sum is rounded, then multiplied by r, as for the variance. At the size
            # of a transformer's tokens, rounding each Δy * scale first gives a different Δx.
            rng = Xoshiro(14)
            ps, st, x = layernorm_setup(rng, P16, (72, 1), (72, 65, 2))
            ql = QuireLayerNorm((72, 1); posit=P16, dims=1)
            C = randposit(rng, P16, 72, 65, 2)
            gx = only(Zygote.gradient(x -> sum(C .* first(ql(x, ps, st))), x))
            @test gx == first(reference_layernorm_gradients(P16, x, ps.scale, ε16, C, (1,)))
            @test gx != first(reference_layernorm_gradients(P16, x, ps.scale, ε16, C, (1,); rounded_g=true))
        end

        @testset "Float32 inputs and parameters get Float32 gradients" begin
            rng = Xoshiro(11)
            ql = QuireLayerNorm((3, 1), relu; posit=P16, dims=1)
            ps, st = Lux.setup(rng, ql)
            ps32 = map(p -> Float32.(p), ps)
            x = randn(rng, Float32, 3, 4, 2)
            gx, gps = Zygote.gradient((x, ps) -> sum(first(ql(x, ps, st))), x, ps32)
            @test gx isa Array{Float32,3}
            @test gps.scale isa Array{Float32,3} && gps.bias isa Array{Float32,3}
        end

        @testset "NaR propagates through its group without stopping" begin
            ps, st, x = layernorm_setup(Xoshiro(12), P16, (4, 1), (4, 3, 5))
            x[2, 3, 1] = P16(NaN)
            y = first(QuireLayerNorm((4, 1); posit=P16, dims=1)(x, ps, st))
            @test all(isnan, y[:, 3, 1]) && count(isnan, y) == 4
        end

        @testset "trains inside a Chain with QuireDense" begin
            rng = Xoshiro(13)
            model = Chain(
                QuireDense(3 => 8; posit=P32),
                QuireLayerNorm((8, 1), tanh; dims=1, posit=P32),
                QuireDense(8 => 1; posit=P32),
            )
            ps, st = Lux.setup(rng, model)
            x = randn(rng, Float32, 3, 5, 16)  # (features, tokens, batch)
            y = sum(x; dims=1) .* 0.1f0 .+ 0.05f0 .* x[1:1, :, :] .^ 2
            loss(ps) = sum(abs2, first(model(x, ps, st)) .- y) / length(y)
            opt = Optimisers.setup(Optimisers.Adam(0.01f0), ps)
            loss0 = Float64(loss(ps))
            for _ in 1:100
                g = only(Zygote.gradient(loss, ps))
                opt, ps = Optimisers.update(opt, ps, g)
            end
            @test eltype(ps.layer_2.scale) === P32
            @test Float64(loss(ps)) < loss0 / 10
        end
    end

    @testset "QuireMultiHeadAttention" begin
        # (dims, keywords, input feature sizes (q, k, v), q_len, kv_len) for comparisons with
        # MultiHeadAttention.
        CONFIGS = [
            (8, (; nheads=2), (8, 8, 8), 5, 5),
            (6 => 4 => 5, (; nheads=2), (6, 6, 6), 4, 7),
            ((6, 5, 4) => (4, 6) => 3, (; nheads=2, dense_kwargs=(; use_bias=true, init_bias=Lux.rand32)),
                (6, 5, 4), 4, 7),
            (8, (; nheads=4, is_causal=true), (8, 8, 8), 6, 6),
        ]
        NAMES = (:q_proj, :k_proj, :v_proj, :out_proj)

        @testset "construction" begin
            m = QuireMultiHeadAttention(8; nheads=2, posit=Posit{16,1})
            @test m isa QuireMultiHeadAttention{P16}
            @test sprint(show, m) == "QuireMultiHeadAttention(8; nheads=2, posit=Posit{16,1})"
            @test sprint(show, MIME"text/plain"(), m) == sprint(show, m)
            @test sprint(show, QuireMultiHeadAttention((3, 4, 5) => (6, 8) => 7; nheads=2,
                attention_dropout_probability=0.1f0, is_causal=true)) ==
                "QuireMultiHeadAttention((3, 4, 5) => (6, 8) => 7; nheads=2, attention_dropout_probability=0.10000000149011612, is_causal=true, posit=Posit{32,2})"
            @test sprint(show, QuireMultiHeadAttention(4 => 6 => 3)) ==
                "QuireMultiHeadAttention(4 => 6 => 3; nheads=1, posit=Posit{32,2})"
            @test QuireMultiHeadAttention(8) isa QuireMultiHeadAttention{P32}  # default posit
            for (dims, kw, _, _, _) in CONFIGS
                qm, lm = QuireMultiHeadAttention(dims; posit=P16, kw...), MultiHeadAttention(dims; kw...)
                @test Lux.parameterlength(qm) == Lux.parameterlength(lm)
                @test Lux.statelength(qm) == Lux.statelength(lm)
            end
            @test_throws ArgumentError QuireMultiHeadAttention(8; nheads=3)  # 3 doesn't divide 8
            @test_throws ArgumentError QuireMultiHeadAttention(8 => (8, 6) => 8; nheads=4)
            @test_throws ArgumentError QuireMultiHeadAttention((8, 8) => 8 => 8)
            @test_throws ArgumentError QuireMultiHeadAttention((8, 8, 8))
            @test_throws Exception QuireMultiHeadAttention(8; posit=Posit{24,2})  # no quire for (24, 2)
        end

        @testset "initial parameters and states match MultiHeadAttention up to rounding ($P)" for P in (P8, P16, P32)
            dims = (6, 5, 4) => (4, 6) => 3
            kw = (; nheads=2, dense_kwargs=(; use_bias=true, init_bias=Lux.rand32),
                attention_dropout_probability=0.1f0)
            ps_q, st_q = Lux.setup(Xoshiro(1), QuireMultiHeadAttention(dims; posit=P, kw...))
            ps_l, st_l = Lux.setup(Xoshiro(1), MultiHeadAttention(dims; kw...))
            for n in NAMES
                @test ps_q[n].weight isa Matrix{P} && ps_q[n].weight == P.(ps_l[n].weight)
                @test ps_q[n].bias isa Vector{P} && ps_q[n].bias == P.(ps_l[n].bias)
            end
            @test ps_q.attention_dropout == ps_l.attention_dropout == NamedTuple()
            @test st_q == st_l
        end

        @testset "quire_attention: every sum is one quire accumulation ($P)" for P in (P8, P16, P32)
            rng = Xoshiro(2)
            q, k, v = randposit(rng, P, 4, 2, 5, 3), randposit(rng, P, 4, 2, 6, 3), randposit(rng, P, 3, 2, 6, 3)
            for mask in (nothing, rand(rng, Bool, 6, 5, 1, 3) .| (1:6 .== 1))  # key 1 always visible
                x, α = quire_attention(q, k, v; mask)
                @test x isa Array{P,4} && size(x) == (3, 2, 5, 3)
                @test α isa Array{P,4} && size(α) == (6, 5, 2, 3)
                @test (x, α) == reference_attention(P, q, k, v, mask)
            end
            causal = [s <= l for s in 1:6, l in 1:5]
            @test quire_attention(q, k, v; is_causal=true) == reference_attention(P, q, k, v, causal)
            @test quire_attention(q, k, v; is_causal=false) == quire_attention(q, k, v)
            # More batch dimensions are flattened.
            x, α = quire_attention(q, k, v)
            x5, α5 = quire_attention(reshape(q, 4, 2, 5, 1, 3), reshape(k, 4, 2, 6, 1, 3), reshape(v, 3, 2, 6, 1, 3))
            @test x5 == reshape(x, 3, 2, 5, 1, 3) && α5 == reshape(α, 6, 5, 2, 1, 3)
        end

        @testset "a query that sees no key gets NaR weights, without stopping" begin
            rng = Xoshiro(3)
            q, k, v = randposit(rng, P16, 4, 2, 5, 3), randposit(rng, P16, 4, 2, 6, 3), randposit(rng, P16, 3, 2, 6, 3)
            mask = trues(6, 5)
            mask[:, 2] .= false
            x, α = quire_attention(q, k, v; mask)
            @test all(isnan, α[:, 2, :, :]) && count(isnan, α) == 6 * 2 * 3
            @test all(isnan, x[:, :, 2, :]) && count(isnan, x) == 3 * 2 * 3
        end

        @testset "the layer: QuireDense projections around quire_attention ($P)" for P in (P8, P16, P32)
            rng = Xoshiro(4)
            m = QuireMultiHeadAttention((6, 5, 4) => (4, 6) => 3; nheads=2, posit=P,
                dense_kwargs=(; use_bias=true, init_bias=Lux.rand32))
            ps, st = Lux.setup(rng, m)
            q, k, v = randposit(rng, P, 6, 4, 2), randposit(rng, P, 5, 7, 2), randposit(rng, P, 4, 7, 2)
            mask = rand(rng, Bool, 7, 4) .| (1:7 .== 1)
            (y, α), st_out = m((q, k, v, mask), ps, st)
            ry, rα, _ = reference_mha(P, ps, 2, q, k, v, mask)
            @test y isa Array{P,3} && size(y) == (3, 4, 2) && y == ry
            @test α isa Array{P,4} && size(α) == (7, 4, 2, 2) && α == rα
            @test st_out == st
            # Self-attention and (q, kv) project a shared input with stacked weights, with the
            # same result as separate projections.
            ms = QuireMultiHeadAttention(8; nheads=2, posit=P)
            ps, st = Lux.setup(rng, ms)
            x, kv = randposit(rng, P, 8, 5, 2), randposit(rng, P, 8, 6, 2)
            @test first(ms(x, ps, st)) == first(ms((x, copy(x), copy(x)), ps, st)) ==
                reference_mha(P, ps, 2, x, x, x)[1:2]
            @test first(ms((x, kv), ps, st)) == first(ms((x, kv, copy(kv)), ps, st)) ==
                reference_mha(P, ps, 2, x, kv, kv)[1:2]
            # More batch dimensions.
            (y, α), _ = ms(x, ps, st)
            (y4, α4), _ = ms(reshape(x, 8, 5, 1, 2), ps, st)
            @test y4 == reshape(y, 8, 5, 1, 2) && α4 == reshape(α, 5, 5, 2, 1, 2)
        end

        @testset "agrees with MultiHeadAttention ($dims, $kw)" for (dims, kw, ins, Lq, Lk) in CONFIGS
            rng = Xoshiro(5)
            qm, lm = QuireMultiHeadAttention(dims; posit=P32, kw...), MultiHeadAttention(dims; kw...)
            ps, st = Lux.setup(rng, qm)
            q = P32.(randn(rng, ins[1], Lq, 2) ./ 2)
            k = P32.(randn(rng, ins[2], Lk, 2) ./ 2)
            v = P32.(randn(rng, ins[3], Lk, 2) ./ 2)
            self = ins[1] == ins[2] == ins[3] && Lq == Lk
            inputs = Any[(q, k, v)]
            ins[2] == ins[3] && push!(inputs, (q, k))
            self && push!(inputs, q)
            haskey(kw, :is_causal) || push!(inputs, (q, k, v, rand(rng, Bool, Lk, Lq, 1, 2) .| (1:Lk .== 1)))
            for input in inputs
                (y, α), _ = qm(input, ps, st)
                (ye, αe), _ = lm(exact_input(input), Lux.fmap(exact, ps), st)
                @test Float64.(y) ≈ Float64.(ye) rtol = 1e-6
                @test Float64.(α) ≈ Float64.(αe) rtol = 1e-6
            end
            C = P32.(randn(rng, last(dims isa Pair ? last(dims) : dims), Lq, 2))
            ps64 = Lux.fmap(p -> Float64.(p), ps)
            g = Zygote.gradient((q, k, v, ps) -> sum(C .* first(first(qm((q, k, v), ps, st)))), q, k, v, ps)
            r = Zygote.gradient(
                (q, k, v, ps) -> sum(Float64.(C) .* first(first(lm((q, k, v), ps, st)))),
                Float64.(q), Float64.(k), Float64.(v), ps64,
            )
            for i in 1:3
                @test g[i] isa Array{P32,3}
                @test Float64.(g[i]) ≈ r[i] rtol = 1e-6
            end
            for n in NAMES, f in keys(ps[n])
                if (n, f) == (:k_proj, :bias)
                    # Exactly 0: a key bias adds the same amount to every logit of a query, which
                    # the softmax ignores. Only rounding noise is left, in both layers.
                    @test maximum(abs, Float64.(g[4][n][f])) < 1e-7
                else
                    @test Float64.(g[4][n][f]) ≈ r[4][n][f] rtol = 1e-6
                end
            end
            if self
                gx = only(Zygote.gradient(x -> sum(C .* first(first(qm(x, ps, st)))), q))
                rx = only(Zygote.gradient(x -> sum(Float64.(C) .* first(first(lm(x, ps64, st)))), Float64.(q)))
                @test Float64.(gx) ≈ rx rtol = 1e-6
            end
        end

        @testset "quire result is more accurate than MultiHeadAttention in posit arithmetic" begin
            rng = Xoshiro(6)
            qm, lm = QuireMultiHeadAttention(64; nheads=4, posit=P16), MultiHeadAttention(64; nheads=4)
            ps, st = Lux.setup(rng, qm)
            x = P16.(randn(rng, 64, 16, 2) ./ 2)
            (y_exact, _), _ = lm(exact(x), Lux.fmap(exact, ps), st)
            err(y) = Float64(sqrt(sum(abs2, exact(y) .- y_exact) / sum(abs2, y_exact)))
            y_quire = first(first(qm(x, ps, st)))
            y_posit = first(first(lm(x, ps, st)))  # MultiHeadAttention with posit inputs rounds per op
            @test err(y_quire) < 0.001
            @test err(y_quire) < err(y_posit) / 3
        end

        @testset "gradients: every entry is one quire accumulation" begin
            rng = Xoshiro(10)
            q, k, v = randposit(rng, P16, 4, 2, 5, 3), randposit(rng, P16, 4, 2, 6, 3), randposit(rng, P16, 3, 2, 6, 3)
            C = randposit(rng, P16, 3, 2, 5, 3)
            for mask in (nothing, rand(rng, Bool, 6, 5) .| (1:6 .== 1))
                # For loss = sum(C .* x), the cotangent of x is exactly C.
                g = Zygote.gradient((q, k, v) -> sum(C .* first(quire_attention(q, k, v; mask))), q, k, v)
                _, α = reference_attention(P16, q, k, v, mask)
                @test all(gi -> gi isa Array{P16,4}, g)
                @test g == reference_attention_gradients(P16, q, k, v, α, C)
            end
            # In self-attention, the gradient of the input sums over the three projections in
            # one quire.
            m = QuireMultiHeadAttention(8; nheads=2, posit=P16)
            ps, st = Lux.setup(rng, m)
            x, Cy = randposit(rng, P16, 8, 5, 2), randposit(rng, P16, 8, 5, 2)
            gx, gps = Zygote.gradient((x, ps) -> sum(Cy .* first(first(m(x, ps, st)))), x, ps)
            rx, rps = reference_self_attention_gradients(P16, ps, 2, x, Cy)
            @test gx isa Array{P16,3} && gx == rx
            @test all(n -> gps[n].weight == rps[n], NAMES)
        end

        @testset "attention dropout is Lux's Dropout on the attention weights" begin
            rng = Xoshiro(7)
            p = 0.3f0  # 1 / (1 - p) differs between posit and Float32 arithmetic here
            md = QuireMultiHeadAttention(8; nheads=2, posit=P16, attention_dropout_probability=p)
            m0 = QuireMultiHeadAttention(8; nheads=2, posit=P16)
            # The probability is rounded to the posit, so Dropout computes 1 / (1 - p) in posit
            # arithmetic.
            @test md.attention_dropout.p === P16(p)
            @test md.attention_dropout.q === one(P16) / (one(P16) - P16(p))
            @test QuireMultiHeadAttention(8; attention_dropout_probability=0.1f0, posit=P8).attention_dropout.p ==
                P8(0.09375)
            ps, st = Lux.setup(rng, md)
            st0 = Lux.initialstates(rng, m0)
            x = randposit(rng, P16, 8, 5, 3)
            (y, α), st_new = md(x, ps, st)
            (_, α0), _ = m0(x, ps, st0)
            α_drop, drop_st = Dropout(P16(p))(α0, NamedTuple(), st.attention_dropout)
            @test α == α_drop && st_new.attention_dropout == drop_st
            @test 0 < count(iszero, α) < length(α)
            # The values are weighted with the weights after dropout.
            V = split_heads(reference_projection(P16, ps.v_proj, x), 2)
            @test y == reference_projection(P16, ps.out_proj, join_heads(reference_values(P16, V, α)))
            # No dropout in test mode.
            @test first(md(x, ps, Lux.testmode(st))) == first(m0(x, ps, st0))
            gx = only(Zygote.gradient(x -> sum(first(first(md(x, ps, st)))), x))
            @test gx isa Array{P16,3} && !any(isnan, gx)
        end

        @testset "input checks" begin
            rng = Xoshiro(8)
            m = QuireMultiHeadAttention(8; nheads=2, posit=P16)
            ps, st = Lux.setup(rng, m)
            x = randposit(rng, P16, 8, 5, 2)
            @test_throws DimensionMismatch m(x[:, :, 1], ps, st)            # no batch dimension, as in Lux
            @test_throws DimensionMismatch m(x[1:6, :, :], ps, st)          # wrong number of features
            @test_throws DimensionMismatch m((x, x[:, 1:4, :], x), ps, st)  # keys and values of different lengths
            @test_throws DimensionMismatch m((x, x, x[:, :, 1:1]), ps, st)  # different batch sizes
            @test_throws DimensionMismatch m((x, x, x, trues(5, 4)), ps, st)  # the mask doesn't broadcast
            @test_throws ArgumentError m((x, x, x, ones(5, 5)), ps, st)     # not a Bool mask
            @test_throws ArgumentError m((x, x, x, trues(5, 5), 1), ps, st)
            mc = QuireMultiHeadAttention(8; nheads=2, posit=P16, is_causal=false)
            @test_throws ArgumentError mc((x, x, x, trues(5, 5)), ps, st)   # a mask and is_causal
            q = randposit(rng, P16, 4, 2, 5, 3)
            @test_throws DimensionMismatch quire_attention(q[:, :, :, 1], q[:, :, :, 1], q[:, :, :, 1])
            @test_throws DimensionMismatch quire_attention(q, q[1:3, :, :, :], q)  # different head_dim
            @test_throws DimensionMismatch quire_attention(q, q[:, 1:1, :, :], q[:, 1:1, :, :])  # grouped k, v
        end

        @testset "Float32 inputs and parameters get Float32 gradients" begin
            rng = Xoshiro(11)
            m = QuireMultiHeadAttention(4; nheads=2, posit=P16, dense_kwargs=(; use_bias=true))
            ps, st = Lux.setup(rng, m)
            ps32 = Lux.fmap(p -> Float32.(p), ps)
            x = randn(rng, Float32, 4, 3, 2)
            gx, gps = Zygote.gradient((x, ps) -> sum(first(first(m(x, ps, st)))), x, ps32)
            @test gx isa Array{Float32,3}
            @test gps.q_proj.weight isa Matrix{Float32} && gps.v_proj.bias isa Vector{Float32}
            @test gps.out_proj.weight isa Matrix{Float32}
            @test first(m(x, ps32, st)) == first(m(P16.(x), ps, st))  # rounded first
        end

        @testset "NaR propagates without stopping" begin
            rng = Xoshiro(12)
            m = QuireMultiHeadAttention(8; nheads=2, posit=P16, is_causal=true)
            ps, st = Lux.setup(rng, m)
            x = randposit(rng, P16, 8, 5, 2)
            x[2, 3, 1] = P16(NaN)
            (y, α), _ = m(x, ps, st)
            # Token 3 of the first sequence is NaR, and so are its query, key and value. Queries
            # 3 to 5 see it: their weights for the keys they see and their outputs are NaR, and
            # their other weights stay 0. Queries 1 and 2 don't see it: their weight for it is
            # 0, and UniversalNumbers' quire drops a product with a zero factor, even NaR * 0.
            # (MultiHeadAttention gives NaN there, since 0 * NaN = NaN.)
            visible = [s <= l for s in 1:5, l in 1:5, h in 1:2]
            α1 = α[:, :, :, 1]
            @test all(isnan, α1[:, 3:5, :][visible[:, 3:5, :]]) && all(iszero, α1[.!visible])
            @test !any(isnan, α1[:, 1:2, :])
            @test !any(isnan, y[:, 1:2, 1]) && all(isnan, y[:, 3:5, 1])
            @test !any(isnan, α[:, :, :, 2]) && !any(isnan, y[:, :, 2])
        end

        @testset "trains inside a transformer encoder block" begin
            rng = Xoshiro(13)
            model = Chain(
                SkipConnection(Chain(
                    QuireLayerNorm((8, 1); dims=1, posit=P32),
                    QuireMultiHeadAttention(8; nheads=2, posit=P32),
                    WrappedFunction(first),
                ), +),
                QuireDense(8 => 1; posit=P32),
            )
            ps, st = Lux.setup(rng, model)
            x = randn(rng, Float32, 8, 5, 8)  # (features, tokens, batch)
            y = 0.1f0 .* sum(x[1:1, :, :]; dims=2)  # every token predicts a sum over all tokens
            loss(ps) = sum(abs2, first(model(x, ps, st)) .- y) / (5 * length(y))
            opt = Optimisers.setup(Optimisers.Adam(0.01f0), ps)
            loss0 = Float64(loss(ps))
            for _ in 1:60
                g = only(Zygote.gradient(loss, ps))
                opt, ps = Optimisers.update(opt, ps, g)
            end
            @test eltype(ps.layer_1.layer_2.q_proj.weight) === P32
            @test Float64(loss(ps)) < loss0 / 10
        end
    end

    @testset "QuireSkipConnection" begin
        ε16 = P16(1.0f-5)
        # A branch as in a transformer's residual connection, with a layer norm first.
        branch(P=P16) = Chain(QuireLayerNorm((6, 1), tanh; dims=1, posit=P),
            QuireDense(6 => 6; posit=P), Dropout(P(0.25)))
        # The gradients of sum(C .* y) with respect to the input and the parameters.
        gradients(m, x, ps, st, C) = Zygote.gradient((x, ps) -> sum(C .* first(m(x, ps, st))), x, ps)

        @testset "construction" begin
            ln = QuireLayerNorm((6, 1); dims=1, posit=P16)
            s = QuireSkipConnection(ln, +)
            @test s.layers === ln && s.connection === (+) && s.name === nothing
            @test QuireSkipConnection(; layers=ln, connection=(-), name="residual").name == "residual"
            @test_throws ArgumentError QuireSkipConnection(ln, NoOpLayer())  # a layer as connection
            # The parameters and states are those of the layers, as for SkipConnection.
            @test Lux.setup(Xoshiro(1), QuireSkipConnection(branch(), +)) ==
                Lux.setup(Xoshiro(1), SkipConnection(branch(), +))
            # It prints as SkipConnection does.
            @test sprint(show, MIME"text/plain"(), QuireSkipConnection(branch(), +)) ==
                "Quire" * sprint(show, MIME"text/plain"(), SkipConnection(branch(), +))
        end

        @testset "forward pass and states are those of SkipConnection" begin
            rng = Xoshiro(30)
            ps, st = Lux.setup(rng, branch())
            x = randposit(rng, P16, 6, 5, 3)
            for connection in (+, -), input in (x, Float32.(x)), state in (st, Lux.testmode(st))
                @test QuireSkipConnection(branch(), connection)(input, ps, state) ==
                    SkipConnection(branch(), connection)(input, ps, state)
            end
        end

        @testset "gradients: the skip's cotangent enters the layer norm's quire ($shape, dims=$dims)" for (shape, dims, xs) in LN_CASES
            rng = Xoshiro(31)
            ps, st, x = layernorm_setup(rng, P16, shape, xs)
            ql = QuireLayerNorm(shape; posit=P16, dims)
            C = randposit(rng, P16, xs...)
            R = reduced_dims(length(xs), ndims(ps.scale), dims)
            # For loss = sum(C .* y), the cotangents of the layer norm's output and of the skip
            # are both exactly C.
            gx, gps = gradients(QuireSkipConnection(ql, +), x, ps, st, C)
            rx, rscale, rbias = reference_layernorm_gradients(P16, x, ps.scale, ε16, C, R; skip=C)
            @test gx isa Array{P16,length(xs)} && gx == rx
            @test gps.scale == rscale && gps.bias == rbias
            # SkipConnection rounds the layer norm's gradient, then adds C and rounds again.
            lx, lps = gradients(SkipConnection(ql, +), x, ps, st, C)
            @test lx == C .+ first(reference_layernorm_gradients(P16, x, ps.scale, ε16, C, R))
            @test lx != gx && lps == gps
            if dims !== nothing  # without a scale, dims=nothing is an error
                nl = QuireSkipConnection(QuireLayerNorm(shape; posit=P16, dims, affine=false), +)
                gx = only(Zygote.gradient(x -> sum(C .* first(nl(x, NamedTuple(), st))), x))
                @test gx == first(reference_layernorm_gradients(P16, x, nothing, ε16, C, R; skip=C))
            end
        end

        @testset "gradients through a Chain: the layer norm's cotangent comes from the layers after it" begin
            rng = Xoshiro(32)
            m = QuireSkipConnection(branch(), -)  # y = branch(x) - x: the skip's cotangent is -C
            ps, st = Lux.setup(rng, m)
            st = Lux.testmode(st)
            x, C = randposit(rng, P16, 6, 5, 3), randposit(rng, P16, 6, 5, 3)
            gx, gps = gradients(m, x, ps, st, C)
            # The cotangent of the layer norm's output before its activation, Δz.
            ln, dense = m.layers.layers.layer_1, m.layers.layers.layer_2
            z = quire_layernorm(x, ps.layer_1.scale, ps.layer_1.bias, 1)
            σ = NNlib.fast_act(tanh, z)  # as QuireLayerNorm applies its activation
            Δz = only(Zygote.gradient(z -> sum(C .* first(dense(σ.(z), ps.layer_2, st.layer_2))), z))
            @test gx == first(reference_layernorm_gradients(P16, x, ps.layer_1.scale, ε16, Δz, (1,); skip=-C))
            lx, lps = gradients(SkipConnection(branch(), -), x, ps, st, C)
            @test lx != gx && lps == gps
            # A Chain nested as the first layer starts with the same layer norm.
            nested = QuireSkipConnection(Chain(Chain(ln, dense), NoOpLayer()), -)
            ps_n = (; layer_1=(; layer_1=ps.layer_1, layer_2=ps.layer_2), layer_2=NamedTuple())
            st_n = (; layer_1=(; layer_1=st.layer_1, layer_2=st.layer_2), layer_2=NamedTuple())
            @test first(gradients(nested, x, ps_n, st_n, C)) == gx
        end

        @testset "otherwise, the gradients are those of SkipConnection" begin
            rng = Xoshiro(33)
            ln = QuireLayerNorm((6, 1); dims=1, posit=P16)
            x, C = randposit(rng, P16, 6, 5, 3), randposit(rng, P16, 6, 5, 3)
            cases = [
                (Chain(QuireDense(6 => 6; posit=P16), ln), +),  # the branch starts with another layer
                (ln, (a, b) -> a),                              # the skip is not used
                (ln, (a, b) -> b),                              # the branch is not used
                (QuireLayerNorm((6, 1); dims=1, posit=P32), +), # x isn't in the layer norm's posit
            ]
            for (layers, connection) in cases, input in (x, Float32.(x))
                ps, st = Lux.setup(rng, layers)
                @test gradients(QuireSkipConnection(layers, connection), input, ps, st, C) ==
                    gradients(SkipConnection(layers, connection), input, ps, st, C)
            end
        end
    end

    @testset "QuireVisionTransformerEncoder" begin
        # The four Dropout layers of a block: on the attention weights, after attention, and
        # two in the MLP.
        function block_dropouts(block)
            attention, mlp = block.layers.layer_1.layers, block.layers.layer_2.layers
            return (attention.layer_2.attention_dropout, attention.layer_4, mlp.layer_3, mlp.layer_5)
        end

        @testset "construction" begin
            blocks = QuireVisionTransformerEncoder(72, 5, 6; mlp_ratio=2.0, dropout_rate=0.1f0,
                posit=Posit{16,1})
            @test blocks isa Vector{<:Chain} && length(blocks) == 5
            for block in blocks
                @test block.layers.layer_1 isa QuireSkipConnection && block.layers.layer_1.connection === +
                @test block.layers.layer_2 isa QuireSkipConnection && block.layers.layer_2.connection === +
                attention, mlp = block.layers.layer_1.layers.layers, block.layers.layer_2.layers.layers
                @test keys(attention) == (:layer_1, :layer_2, :layer_3, :layer_4)
                @test sprint(show, attention.layer_1) ==
                    "QuireLayerNorm((72, 1), affine=true, dims=1, posit=Posit{16,1})"
                @test sprint(show, attention.layer_2) ==
                    "QuireMultiHeadAttention(72; nheads=6, attention_dropout_probability=0.100006103515625, posit=Posit{16,1})"
                @test attention.layer_3 isa WrappedFunction{typeof(first)}
                @test attention.layer_4 isa Dropout{P16}
                @test keys(mlp) == (:layer_1, :layer_2, :layer_3, :layer_4, :layer_5)
                @test sprint(show, mlp.layer_1) ==
                    "QuireLayerNorm((72, 1), affine=true, dims=1, posit=Posit{16,1})"
                @test sprint(show, mlp.layer_2) == "QuireDense(72 => 144, gelu_tanh, posit=Posit{16,1})"
                @test mlp.layer_3 isa Dropout{P16} && mlp.layer_5 isa Dropout{P16}
                @test sprint(show, mlp.layer_4) == "QuireDense(144 => 72, posit=Posit{16,1})"
            end
            qe, le = micro_encoder(QuireVisionTransformerEncoder; posit=P16), micro_encoder(VisionTransformerEncoder)
            @test Lux.parameterlength(qe) == Lux.parameterlength(le) == 209880
            @test Lux.statelength(qe) == Lux.statelength(le)
            # As with VisionTransformerEncoder, a Chain splices the blocks in among its layers.
            @test length(Chain(QuireDense(3 => 8), QuireVisionTransformerEncoder(8, 2, 2), QuireDense(8 => 1)).layers) == 4
            # Without dropout, every Dropout is a NoOpLayer, as in VisionTransformerEncoder.
            @test all(d -> d isa NoOpLayer, block_dropouts(only(QuireVisionTransformerEncoder(8, 1, 2))))
            @test all(d -> d isa NoOpLayer, block_dropouts(only(VisionTransformerEncoder(8, 1, 2))))
            mlp = only(QuireVisionTransformerEncoder(8, 1, 2)).layers.layer_2.layers.layers
            @test mlp.layer_2 isa QuireDense{P32}  # default posit
            @test mlp.layer_2.out_dims == 32       # default mlp_ratio = 4
            @test isempty(QuireVisionTransformerEncoder(8, 0, 2))
            @test_throws ArgumentError QuireVisionTransformerEncoder(8, 1, 3)  # 3 heads don't divide 8
            @test_throws Exception QuireVisionTransformerEncoder(8, 1, 2; posit=Posit{24,2})  # no quire
        end

        @testset "initial parameters and states match VisionTransformerEncoder up to rounding ($P)" for P in (P8, P16, P32)
            ps_q, st_q = Lux.setup(Xoshiro(1), micro_encoder(QuireVisionTransformerEncoder; posit=P))
            ps_l, st_l = Lux.setup(Xoshiro(1), micro_encoder(VisionTransformerEncoder))
            @test all(p -> p isa Array{P}, param_leaves(ps_q))
            @test ps_q == Lux.fmap(p -> P.(p), ps_l)
            @test st_q == st_l
        end

        @testset "every dropout probability is rounded to the posit ($P)" for P in (P8, P16, P32)
            p = P(0.1f0)
            for block in QuireVisionTransformerEncoder(72, 5, 6; dropout_rate=0.1f0, posit=P),
                    d in block_dropouts(block)
                # So Dropout computes 1 / (1 - p) in posit arithmetic.
                @test d.p === p && d.q === one(P) / (one(P) - p)
            end
            P == P8 && @test p == P8(0.09375)
        end

        # The relative error of an array, or of all the gradients of the parameters, against a
        # Float64 reference.
        flat_leaves(a) = reduce(vcat, [vec(Float64.(l)) for l in param_leaves(a)])
        relative_error(a, ref) = sqrt(sum(abs2, flat_leaves(a) .- flat_leaves(ref)) / sum(abs2, flat_leaves(ref)))

        @testset "agrees with VisionTransformerEncoder (MicroscopicVit, Posit{32,2})" begin
            rng = Xoshiro(20)
            qe, le = micro_encoder(QuireVisionTransformerEncoder; posit=P32), micro_encoder(VisionTransformerEncoder)
            ps, st = Lux.setup(rng, qe)
            ps64 = Lux.fmap(p -> Float64.(p), ps)
            x = P32.(randn(rng, 72, MICRO_TOKENS, 1))
            st_test = Lux.testmode(st)
            y = first(qe(x, ps, st_test))
            @test y isa Array{P32,3} && size(y) == size(x)
            @test Float64.(y) ≈ first(le(Float64.(x), ps64, st_test)) rtol = 1e-6
            # Gradients without dropout: Dropout(0) is a NoOpLayer, so training mode is test mode.
            q0 = micro_encoder(QuireVisionTransformerEncoder; posit=P32, dropout_rate=0.0f0)
            l0 = micro_encoder(VisionTransformerEncoder; dropout_rate=0.0f0)
            st0 = Lux.initialstates(rng, q0)
            C = P32.(randn(rng, 72, MICRO_TOKENS, 1))
            g = Zygote.gradient((x, ps) -> sum(C .* first(q0(x, ps, st0))), x, ps)
            r = Zygote.gradient((x, ps) -> sum(Float64.(C) .* first(l0(x, ps, st0))), Float64.(x), ps64)
            @test g[1] isa Array{P32,3}
            @test Float64.(g[1]) ≈ r[1] rtol = 1e-6
            @test length(param_leaves(g[2])) == length(param_leaves(r[2])) == 5 * 12  # 12 arrays per block
            for (gp, rp) in zip(param_leaves(g[2]), param_leaves(r[2]))
                @test gp isa Array{P32}
                @test Float64.(gp) ≈ rp rtol = 1e-6
            end
        end

        @testset "quire result is more accurate than VisionTransformerEncoder in posit arithmetic (MicroscopicVit, Posit{16,1})" begin
            rng = Xoshiro(21)
            q0 = micro_encoder(QuireVisionTransformerEncoder; posit=P16, dropout_rate=0.0f0)
            l0 = micro_encoder(VisionTransformerEncoder; dropout_rate=0.0f0)
            ps, st = Lux.setup(rng, q0)
            ps64 = Lux.fmap(p -> Float64.(p), ps)
            x, C = P16.(randn(rng, 72, MICRO_TOKENS, 2)), P16.(randn(rng, 72, MICRO_TOKENS, 2))
            # VisionTransformerEncoder with posit inputs and parameters rounds after every operation.
            y_quire, y_posit = first(q0(x, ps, st)), first(l0(x, ps, st))
            y_exact = first(l0(Float64.(x), ps64, st))
            @test relative_error(y_quire, y_exact) < 0.001
            @test relative_error(y_quire, y_exact) < relative_error(y_posit, y_exact) / 3
            loss(m, x, ps, C) = sum(C .* first(m(x, ps, st)))
            g_quire = Zygote.gradient((x, ps) -> loss(q0, x, ps, C), x, ps)
            g_posit = Zygote.gradient((x, ps) -> loss(l0, x, ps, C), x, ps)
            g_exact = Zygote.gradient((x, ps) -> loss(l0, x, ps, Float64.(C)), Float64.(x), ps64)
            for i in 1:2  # the input, then every parameter
                @test relative_error(g_quire[i], g_exact[i]) < 0.002
                @test relative_error(g_quire[i], g_exact[i]) < relative_error(g_posit[i], g_exact[i]) / 3
            end
        end

        @testset "training mode: the dropout masks and states of VisionTransformerEncoder (MicroscopicVit, Posit{16,1})" begin
            rng = Xoshiro(22)
            qe, le = micro_encoder(QuireVisionTransformerEncoder; posit=P16), micro_encoder(VisionTransformerEncoder)
            ps, st = Lux.setup(rng, qe)
            x = P16.(randn(rng, 72, MICRO_TOKENS, 1))
            y, st_new = qe(x, ps, st)
            y_posit, st_posit = le(x, ps, st)  # VisionTransformerEncoder in posit arithmetic
            # The same random draws in the same order, so the states advance alike...
            @test st_new == st_posit && st_new != st
            # ... and the same entries are dropped: the outputs differ by rounding, not by dropout.
            @test relative_error(y, y_posit) < 0.01
            @test relative_error(y, first(qe(x, ps, Lux.testmode(st)))) > 0.1
            @test y isa Array{P16,3} && !any(isnan, y)
        end

        @testset "Float32 inputs and parameters get Float32 gradients" begin
            rng = Xoshiro(23)
            model = Chain(QuireVisionTransformerEncoder(8, 2, 2; posit=P16))
            ps, st = Lux.setup(rng, model)
            ps32 = Lux.fmap(p -> Float32.(p), ps)
            x = randn(rng, Float32, 8, 5, 3)
            y, _ = model(x, ps32, st)
            # Every layer rounds x, and the residual + rounds it before adding.
            @test y isa Array{P16,3} && y == first(model(P16.(x), ps, st))
            gx, gps = Zygote.gradient((x, ps) -> sum(first(model(x, ps, st))), x, ps32)
            @test gx isa Array{Float32,3}
            @test all(g -> g isa Array{Float32}, param_leaves(gps))
            gx16, gps16 = Zygote.gradient((x, ps) -> sum(first(model(x, ps, st))), P16.(x), ps)
            @test param_leaves(gps) == map(g -> Float32.(g), param_leaves(gps16))
        end

        @testset "trains as a vision transformer's encoder" begin
            rng = Xoshiro(24)
            model = Chain(
                QuireVisionTransformerEncoder(8, 2, 2; dropout_rate=0.1f0, posit=P32),
                WrappedFunction(x -> x[:, 1, :]),  # pool=:class
                QuireDense(8 => 1; posit=P32),
            )
            ps, st = Lux.setup(rng, model)
            x = randn(rng, Float32, 8, 5, 8)  # (features, tokens, batch)
            y = 0.1f0 .* sum(x[1:1, :, :]; dims=2)[:, 1, :]  # the first token predicts a sum over all tokens
            function loss(ps, st)
                ŷ, st = model(x, ps, st)
                return sum(abs2, ŷ .- y) / length(y), st
            end
            opt = Optimisers.setup(Optimisers.Adam(0.01f0), ps)
            loss0 = Float64(first(loss(ps, Lux.testmode(st))))
            for _ in 1:60
                (_, st), g = Zygote.withgradient(ps -> loss(ps, st), ps)  # st: new dropout masks
                opt, ps = Optimisers.update(opt, ps, only(g))
            end
            @test eltype(ps.layer_1.layer_2.layer_2.weight) === P32
            @test Float64(first(loss(ps, Lux.testmode(st)))) < loss0 / 10
        end
    end
end
