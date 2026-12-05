"""
    QuireMultiHeadAttention(dims; nheads=1, dense_kwargs=(; use_bias=False()),
                            attention_dropout_probability=0.0f0, is_causal=nothing,
                            posit=Posit{32,2})

The multi-head dot-product attention layer of Transformer architectures, evaluated in posit
arithmetic with a quire. It is Lux's `MultiHeadAttention` with each part replaced by its
quire version:

 1. The queries, keys and values are projected by [`QuireDense`](@ref) layers.
 2. They are split into `nheads` heads and attend with [`quire_attention`](@ref).
 3. Attention dropout is applied to the attention weights, as Lux's `Dropout`.
 4. The heads are joined and projected by a `QuireDense` layer.

Every sum (each projection, each dot product of a query and a key, the denominator of the
softmax, and each weighted sum of the values) is accumulated exactly in a quire and rounded
once. The rest is posit arithmetic: the scale `1 / sqrt(head_dim)`, `exp` and the division in
the softmax. The logit `(k ⋅ q) / sqrt(head_dim)` has three factors, but the quire only holds
products of two, so the dot product is rounded before it is scaled. See `quire_attention`
for the details and the gradients.

Projections of the same input array (all three in self-attention, the keys and values for
`(q, kv)`) are computed as one `QuireDense`-style product with their weights stacked. The
outputs are the same as with separate projections. But the gradient of the shared input then
sums over all of them in one quire, so each of its entries is rounded once, rather than
rounding one gradient per projection and adding them in posit arithmetic.

Arguments, keywords, inputs and outputs match Lux's `MultiHeadAttention`, plus `posit`.

## Arguments

  - `dims`: the embedding dimensions of the inputs, the intermediate arrays and the output.
    In the most general case it is `(q_in_dim, k_in_dim, v_in_dim) => (qk_dim, v_dim) => out_dim`.
    It can also take the simpler forms
      + `dims::Int`
      + `in_dim::Int => (qk_dim, v_dim) => out_dim`
      + `in_dim::Int => qkv_dim => out_dim`

## Keyword Arguments

  - `nheads`: number of heads. It must divide `qk_dim` and `v_dim`.
  - `dense_kwargs`: keyword arguments for the four `QuireDense` layers (`use_bias`,
    `init_weight`, `init_bias`). The default is `use_bias=false`, as for `MultiHeadAttention`.
  - `attention_dropout_probability`: dropout probability for the attention weights. It is
    rounded to `posit` when the layer is built (see Attention dropout below).
  - `is_causal`: if `true`, query `l` attends only to keys `1:l`. If it is given (`true` or
    `false`), a mask can't be passed as well.
  - `posit`: posit type for the parameters and arithmetic. It must have a quire in
    UniversalNumbers: `Posit{8,0}`, `Posit{8,1}`, `Posit{8,2}`, `Posit{12,1}`,
    `Posit{16,1}`, `Posit{16,2}`, `Posit{19,2}`, `Posit{19,3}`, `Posit{32,2}`,
    `Posit{64,2}` or `Posit{64,3}`.

## Forward Pass Signatures

```julia
(m::QuireMultiHeadAttention)(qkv, ps, st::NamedTuple)
(m::QuireMultiHeadAttention)((q, kv), ps, st::NamedTuple)
(m::QuireMultiHeadAttention)((q, k, v, [mask = nothing]), ps, st::NamedTuple)
```

## Inputs

  - `qkv`: a single input array used for the queries, keys and values (self-attention)
  - `(q, kv)`: one input array for the queries and one for the keys and values
  - `(q, k, v)`: separate input arrays for the queries, keys and values
  - `mask`: a Bool array, `true` where a query may attend to a key, that broadcasts to the
    size `(kv_len, q_len, nheads, batch_size)` of the attention weights. Queries that can
    attend to no key get NaR weights and outputs, as Lux gives NaN.

`q` has size `(q_in_dim, q_len, batch_size)`, `k` has size `(k_in_dim, kv_len, batch_size)`
and `v` has size `(v_in_dim, kv_len, batch_size)`. More trailing batch dimensions are
allowed, as long as they match. Inputs of other element types are rounded to `posit` first.

## Returns

  - A tuple of two arrays with element type `posit`: the output, of size
    `(out_dim, q_len, batch_size)`, and the attention weights, of size
    `(kv_len, q_len, nheads, batch_size)`, after attention dropout
  - The updated state, as for `MultiHeadAttention`

## Parameters

  - `q_proj`, `k_proj`, `v_proj`, `out_proj`: the parameters of the four `QuireDense` layers
    (`weight`, and `bias` if `use_bias=true`)
  - `attention_dropout`: empty `NamedTuple()`

Initialisation runs exactly as it does for `MultiHeadAttention` and the result is rounded to
`posit`, so the two layers set up with the same RNG start from the same weights up to posit
rounding. Parameters are stored as `posit`. Parameters of another element type (e.g. Float32
master weights) are also accepted: they are rounded to `posit` on each forward pass, and
their gradients come back in their own element type.

## Attention dropout

Attention dropout is Lux's `Dropout` layer, which has no quire version, built with the
probability `p = posit(attention_dropout_probability)`. `Dropout` computes the factor
`1 / (1 - p)` in the type of `p`, so here in posit arithmetic. It then keeps an attention
weight if a random posit exceeds `p`, and multiplies it by that factor, in posit
arithmetic. The rounding of `p` can be coarse in 8-bit posits: `0.1` becomes `0.09375` in
`Posit{8,0}`.
"""
@concrete struct QuireMultiHeadAttention{P<:Posit} <: AbstractLuxContainerLayer{(
    :q_proj, :k_proj, :v_proj, :attention_dropout, :out_proj
)}
    nheads <: Integer
    q_proj <: QuireDense
    k_proj <: QuireDense
    v_proj <: QuireDense
    attention_dropout
    out_proj <: QuireDense
    is_causal <: Union{Bool,Nothing}
end

function attention_dropout_probability(m::QuireMultiHeadAttention)
    return m.attention_dropout isa NoOpLayer ? 0.0f0 : m.attention_dropout.p
end

# Prints the layer in the form of its constructor. (Lux's `MultiHeadAttention` prints
# `q_in_dim => (k_in_dim, v_in_dim) => out_dim`, which reads as other dimensions.)
function Base.show(io::IO, m::QuireMultiHeadAttention{P}) where {P}
    ins = (m.q_proj.in_dims, m.k_proj.in_dims, m.v_proj.in_dims)
    mids = (m.q_proj.out_dims, m.v_proj.out_dims)
    out = m.out_proj.out_dims
    print(io, "QuireMultiHeadAttention(")
    if allequal((ins..., mids..., out))
        print(io, out)
    else
        print(io, allequal(ins) ? first(ins) : ins, " => ", allequal(mids) ? first(mids) : mids,
            " => ", out)
    end
    print(io, "; nheads=", m.nheads)
    p = attention_dropout_probability(m)  # the posit the layer uses, printed exactly
    iszero(p) || print(io, ", attention_dropout_probability=", Float64(p))
    m.is_causal === nothing || print(io, ", is_causal=", m.is_causal)
    print(io, ", posit=", posit_string(P))
    return print(io, ")")
end

Base.show(io::IO, ::MIME"text/plain", m::QuireMultiHeadAttention) = show(io, m)

# The dimensions given as `dims`, in the forms that `MultiHeadAttention` accepts.
mha_dims(dims::Integer) = (; q_in=dims, k_in=dims, v_in=dims, qk=dims, v=dims, out=dims)

function mha_dims(dims::Pair{<:Any,<:Pair})
    ins, mids, out = first(dims), first(last(dims)), last(last(dims))
    ins isa Integer && (ins = (ins, ins, ins))
    mids isa Integer && (mids = (mids, mids))
    ins isa NTuple{3,Integer} && mids isa NTuple{2,Integer} && out isa Integer ||
        throw_mha_dims(dims)
    return (; q_in=ins[1], k_in=ins[2], v_in=ins[3], qk=mids[1], v=mids[2], out)
end

mha_dims(dims) = throw_mha_dims(dims)

function throw_mha_dims(dims)
    throw(ArgumentError("QuireMultiHeadAttention: dims must be an integer or have the form (q_in_dim, k_in_dim, v_in_dim) => (qk_dim, v_dim) => out_dim, got $dims"))
end

function QuireMultiHeadAttention(
    dims;
    nheads::Integer=1,
    dense_kwargs=(; use_bias=False()),
    attention_dropout_probability=0.0f0,
    is_causal::Union{Bool,Nothing}=nothing,
    posit::Type{<:Posit}=Posit{32,2},
)
    d = mha_dims(dims)
    d.qk % nheads == 0 ||
        throw(ArgumentError("QuireMultiHeadAttention: nheads=$nheads must divide qk_dim=$(d.qk)"))
    d.v % nheads == 0 ||
        throw(ArgumentError("QuireMultiHeadAttention: nheads=$nheads must divide v_dim=$(d.v)"))
    P = posit_type(posit)
    dense(in_dims, out_dims) = QuireDense(in_dims => out_dims; dense_kwargs..., posit=P)
    return QuireMultiHeadAttention{P}(
        nheads,
        dense(d.q_in, d.qk),
        dense(d.k_in, d.qk),
        dense(d.v_in, d.v),
        Dropout(P(attention_dropout_probability)),  # so that 1 / (1 - p) is posit arithmetic
        dense(d.v, d.out),
        is_causal,
    )
end

function (m::QuireMultiHeadAttention)(qkv::AbstractArray, ps, st::NamedTuple)
    return apply_attention(m, ps, st, qkv, qkv, qkv)
end

function (m::QuireMultiHeadAttention)(x::Tuple, ps, st::NamedTuple)
    length(x) in 2:4 ||
        throw(ArgumentError("QuireMultiHeadAttention takes qkv, (q, kv) or (q, k, v, [mask]), got a tuple of $(length(x))"))
    return length(x) == 2 ? apply_attention(m, ps, st, x[1], x[2], x[2]) :
        apply_attention(m, ps, st, x...)
end

function check_input(m::QuireMultiHeadAttention, q, k, v)
    ndims(q) >= 3 && ndims(k) >= 3 && ndims(v) >= 3 ||
        throw(DimensionMismatch("$m needs inputs of size (features, tokens, batch...), got sizes $(size(q)), $(size(k)) and $(size(v))"))
    return nothing
end

# `check_input` is non-differentiable (normalize.jl declares it for every argument type).

# The projections `names` (fields of `m`, all `QuireDense` layers) of the same input `x`, as
# a tuple. The weights (and biases) of several projections are stacked into one matrix, so
# they are a single `quire_matmul`. Each output entry is the same quire accumulation as with
# separate `QuireDense` layers. The gradient of `x` is then one quire accumulation per entry
# over all the projections, rounded once, rather than a posit sum of one rounded gradient
# per projection.
function project(m::QuireMultiHeadAttention{P}, ps, x::AbstractArray, names::Tuple) where {P}
    layers = map(n -> getfield(m, n), names)
    W = vcat(map(n -> to_posit(P, ps[n].weight), names)...)
    b = has_bias(first(layers)) ? vcat(map(n -> to_posit(P, ps[n].bias), names)...) : nothing
    Y = quire_matmul(W, to_posit(P, reshape(x, size(x, 1), :)), b)
    return map(rows -> reshape(Y[rows, :], :, size(x)[2:end]...), projection_rows(layers))
end

# The rows of each of the stacked `layers` in their output.
function projection_rows(layers::Tuple)
    stops = cumsum(map(l -> l.out_dims, layers))
    return map((l, stop) -> (stop - l.out_dims + 1):stop, layers, stops)
end

ChainRulesCore.@non_differentiable projection_rows(::Any)

# The projected queries, keys and values. Inputs that are the same array (all three in
# self-attention, the keys and values for `(q, kv)`) are projected together.
function project_qkv(m::QuireMultiHeadAttention, ps, q, k, v)
    if q === k === v
        return project(m, ps, q, (:q_proj, :k_proj, :v_proj))
    elseif k === v
        return (only(project(m, ps, q, (:q_proj,))), project(m, ps, k, (:k_proj, :v_proj))...)
    elseif q === k
        return (project(m, ps, q, (:q_proj, :k_proj))..., only(project(m, ps, v, (:v_proj,))))
    elseif q === v
        qv = project(m, ps, q, (:q_proj, :v_proj))
        return (first(qv), only(project(m, ps, k, (:k_proj,))), last(qv))
    end
    return map((x, n) -> only(project(m, ps, x, (n,))), (q, k, v), (:q_proj, :k_proj, :v_proj))
end

# An array of size `(nheads * features, tokens, batch...)` split into the heads.
split_heads(a, nheads) = reshape(a, size(a, 1) ÷ nheads, nheads, size(a)[2:end]...)

function apply_attention(m::QuireMultiHeadAttention, ps, st, q, k, v, mask=nothing)
    check_input(m, q, k, v)
    q, k, v = project_qkv(m, ps, q, k, v)
    dropout = StatefulLuxLayer(m.attention_dropout, ps.attention_dropout, st.attention_dropout)
    x, α = quire_attention(
        split_heads(q, m.nheads), split_heads(k, m.nheads), split_heads(v, m.nheads);
        mask, m.is_causal, fdrop=dropout,
    )
    x = reshape(x, size(x, 1) * m.nheads, size(x)[3:end]...)
    y, out_st = m.out_proj(x, ps.out_proj, st.out_proj)
    # The projections have no state (`QuireDense` returns its state unchanged).
    return (y, α),
        (; st.q_proj, st.k_proj, st.v_proj, attention_dropout=dropout.st, out_proj=out_st)
end
