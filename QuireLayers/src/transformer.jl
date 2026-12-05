"""
    QuireVisionTransformerEncoder(in_planes, depth, number_heads; mlp_ratio=4.0f0,
                                  dropout_rate=0.0f0, posit=Posit{32,2})

The encoder of the vision transformer evaluated in posit arithmetic with a quire. It is the
vision transformer's `VisionTransformerEncoder` (from Boltz.jl) with every layer replaced by
its quire version, and every `SkipConnection` by a [`QuireSkipConnection`](@ref). Each of
the `depth` blocks is

```julia
Chain(
    QuireSkipConnection(
        Chain(
            QuireLayerNorm((in_planes, 1); dims=1, affine=true, posit),
            QuireMultiHeadAttention(in_planes; nheads=number_heads,
                                    attention_dropout_probability=p, posit),
            WrappedFunction(first),
            Dropout(p),
        ),
        +,
    ),
    QuireSkipConnection(
        Chain(
            QuireLayerNorm((in_planes, 1); dims=1, affine=true, posit),
            QuireDense(in_planes => hidden_planes, gelu; posit),
            Dropout(p),
            QuireDense(hidden_planes => in_planes; posit),
            Dropout(p),
        ),
        +,
    ),
)
```

where `p = posit(dropout_rate)` and `hidden_planes = floor(Int, mlp_ratio * in_planes)`.

Every sum in a block is accumulated exactly in a quire and rounded once: the layer norms,
the projections, attention, and the two dense layers of the MLP. Their forward and backward
passes are described in [`QuireLayerNorm`](@ref), [`QuireMultiHeadAttention`](@ref) and
[`QuireDense`](@ref). In the backward pass this includes the gradient of each residual
connection's input: the cotangent passed straight through the skip is accumulated in the
quire of the layer norm's gradient, as described in [`QuireSkipConnection`](@ref), so that
sum is also rounded once. The rest is plain posit arithmetic, where a quire wouldn't change
the result:

  - The residual `+` adds two posits, which rounds their exact sum once.
  - `Dropout` multiplies each entry by 0 or `1 / (1 - p)`, one product, in both passes.
  - `gelu` is applied to each entry by `QuireDense`, in posit arithmetic, as `Dense` does.

Arguments and keywords match `VisionTransformerEncoder`, plus `posit`.

## Arguments

  - `in_planes`: the embedding dimension of the tokens
  - `depth`: the number of blocks
  - `number_heads`: the number of attention heads. It must divide `in_planes`.

## Keyword Arguments

  - `mlp_ratio`: sets the hidden size of the MLP, `floor(Int, mlp_ratio * in_planes)`. This
    is computed as in `VisionTransformerEncoder`, in the type of `mlp_ratio`, so the two
    have the same sizes.
  - `dropout_rate`: the probability of every dropout, including attention dropout. It is
    rounded to `posit` before the `Dropout` layers are built, so `Dropout` computes
    `1 / (1 - p)` in posit arithmetic, as in `QuireMultiHeadAttention`. The rounding can be
    coarse in 8-bit posits: `0.1` becomes `0.09375` in `Posit{8,0}`. With
    `dropout_rate = 0`, each `Dropout` is a `NoOpLayer`, as in `VisionTransformerEncoder`.
  - `posit`: posit type for the parameters and arithmetic. It must have a quire in
    UniversalNumbers: `Posit{8,0}`, `Posit{8,1}`, `Posit{8,2}`, `Posit{12,1}`,
    `Posit{16,1}`, `Posit{16,2}`, `Posit{19,2}`, `Posit{19,3}`, `Posit{32,2}`,
    `Posit{64,2}` or `Posit{64,3}`.

## Returns

A `Vector` of the `depth` blocks, as `VisionTransformerEncoder` returns. Given to a `Chain`,
alone or among other layers, the blocks are spliced in as layers of that `Chain`, so the
parameters and states have the same structure as with `VisionTransformerEncoder`. Each
block takes an input of size `(in_planes, tokens, batch)` and returns one of the same size.

Initialisation runs exactly as it does for `VisionTransformerEncoder` and the result is
rounded to `posit`, so the two set up with the same RNG start from the same weights up to
posit rounding, and with the same states.

In the vision transformer the input is already posits. An input `x` of another element type
gives the same output as `posit.(x)`, since the layers and the residual `+` all round it
first. Its gradient comes back in its own element type. At the first residual connection,
its two terms are then added in that type, as in `SkipConnection`, not in the quire.
"""
function QuireVisionTransformerEncoder(
    in_planes::Integer,
    depth::Integer,
    number_heads::Integer;
    mlp_ratio=4.0f0,
    dropout_rate=0.0f0,
    posit::Type{<:Posit}=Posit{32,2},
)
    P = posit_type(posit)
    hidden_planes = floor(Int, mlp_ratio * in_planes)
    p = P(dropout_rate)  # so that every Dropout computes 1 / (1 - p) in posit arithmetic
    return [
        Chain(
            QuireSkipConnection(
                Chain(
                    QuireLayerNorm((in_planes, 1); dims=1, affine=true, posit=P),
                    QuireMultiHeadAttention(
                        in_planes; nheads=number_heads, attention_dropout_probability=p,
                        posit=P,
                    ),
                    WrappedFunction(first),
                    Dropout(p),
                ),
                +,
            ),
            QuireSkipConnection(
                Chain(
                    QuireLayerNorm((in_planes, 1); dims=1, affine=true, posit=P),
                    QuireDense(in_planes => hidden_planes, gelu; posit=P),
                    Dropout(p),
                    QuireDense(hidden_planes => in_planes; posit=P),
                    Dropout(p),
                ),
                +,
            ),
        ) for _ in 1:depth
    ]
end
