"""
    QuireSkipConnection(layers, connection; name=nothing)
    QuireSkipConnection(; layers, connection, name=nothing)

A skip connection, as Lux's `SkipConnection(layers, connection)`: it returns
`connection(layers(x), x)`, with the new state of `layers`. It is meant for the residual
connections of a transformer, whose branch starts with a [`QuireLayerNorm`](@ref).

The forward pass is that of `SkipConnection`. In the backward pass, `x` gets two cotangents:
one from `layers`, and one passed back through the skip by `connection`. `SkipConnection`
adds them in posit arithmetic. The gradient from `layers` was already rounded, so each
entry is rounded twice. When `layers` starts with a `QuireLayerNorm` and `x` already has
that layer's posit type, the skip's cotangent `Δskip` is instead accumulated in the quire
that computes the layer norm's gradient:

    Δx = round(Δskip + γ′ * Δy - (1 / s) * a - k * x + k * μ)

so every entry of the gradient of `x` is rounded once. ([`quire_layernorm`](@ref) gives the
other terms.) The branch starts with a `QuireLayerNorm` if `layers` is one, or is a `Chain`
whose first layer starts with one. In every other case, including an input of another
element type, the two cotangents are added as in `SkipConnection`.

## Arguments

  - `layers`: a layer or `Chain` of layers, applied to the input
  - `connection`: a function of two arguments, `layers(x)` and `x`. Unlike in
    `SkipConnection`, it can't be a Lux layer.

## Returns

  - `connection(layers(x), x)`
  - The new state of `layers`

## Parameters and States

Those of `layers`, as for a `SkipConnection` whose connection is a function.
"""
@concrete struct QuireSkipConnection <: AbstractLuxWrapperLayer{:layers}
    layers
    connection
    name
end

function QuireSkipConnection(layers, connection; name=nothing)
    connection isa AbstractLuxLayer &&
        throw(ArgumentError("QuireSkipConnection: the connection must be a function, not the Lux layer $connection"))
    return QuireSkipConnection(layers, connection, name)
end

function QuireSkipConnection(; layers, connection, name=nothing)
    return QuireSkipConnection(layers, connection; name)
end

# Printed as Lux prints a SkipConnection: the connection, then the layers.
Lux.PrettyPrinting.printable_children(l::QuireSkipConnection) = (; l.connection, l.layers)

function (s::QuireSkipConnection)(x, ps, st::NamedTuple)
    (mx, skip), st = branch_and_skip(s.layers, x, ps, st)
    return s.connection(mx, skip), st
end

# `layer(x)`, the input `x` to pass on as the skip, and the new state. If the layer starts
# with a `QuireLayerNorm` of the posit type of `x`, the skip comes out of the layer norm's
# kernel, so its cotangent goes into the quire of `Δx`. Otherwise the skip is plain `x`.
function branch_and_skip(layer, x, ps, st)
    y, st = LuxCore.apply(layer, x, ps, st)
    return (y, x), st
end

function branch_and_skip(
    l::QuireLayerNorm{P}, x::AbstractArray{P}, ps, st::NamedTuple
) where {P}
    scale, bias = layernorm_parameters(l, ps)
    Z, skip = layernorm_and_skip(x, scale, bias, l.dims, l.epsilon)
    return (activate(l, Z), skip), st
end

branch_and_skip(c::Chain, x, ps, st::NamedTuple) = chain_and_skip(c.layers, x, ps, st)

# Lux's `applychain`, with the first layer applied by `branch_and_skip`.
@generated function chain_and_skip(
    layers::NamedTuple{fields}, x, ps, st::NamedTuple{fields}
) where {fields}
    N = length(fields)
    N == 0 && return :(return (x, x), st)
    x_symbols = [gensym() for _ in 1:N]
    st_symbols = [gensym() for _ in 1:N]
    calls = Any[:(
        (($(x_symbols[1]), skip), $(st_symbols[1])) = branch_and_skip(
            layers.$(fields[1]), x, ps.$(fields[1]), st.$(fields[1])
        )
    )]
    for i in 2:N
        push!(calls, :(
            ($(x_symbols[i]), $(st_symbols[i])) = LuxCore.apply(
                layers.$(fields[i]), $(x_symbols[i - 1]), ps.$(fields[i]), st.$(fields[i])
            )
        ))
    end
    push!(calls, :(return ($(x_symbols[N]), skip), NamedTuple{$fields}(($(st_symbols...),))))
    return Expr(:block, calls...)
end
