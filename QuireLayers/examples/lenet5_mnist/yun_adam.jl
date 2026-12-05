# Optimisers.@def writes the supertype as a bare `AbstractRule`, so it must be in scope.
using Optimisers: Optimisers, AbstractRule

"""
    YunAdam(η = 0.001, β = (0.9, 0.999), ϵ = 1e-8)
    YunAdam(; [eta, beta, epsilon])

Created using the Adam implementation in Optimisers.jl.
Modified to match the method in the paper: https://arxiv.org/pdf/2307.16189
"Stabilizing Backpropagation in 16-bit Neural Training with Modified Adam Optimizer" rather than an added epsilon term, the epsilon here caps the minimum value directly.
Note that in practice, the actual epsilon is sqrt(epsilon), not epsilon.
Further modified with anti-rounding safeguards.
Likely has room for optimization.

# Parameters
- Learning rate (`η == eta`): Amount by which gradients are discounted before updating the weights.
- Decay of momentums (`β::Tuple == beta`): Exponential decay for the first (β1) and the second (β2) momentum estimate.
- Machine epsilon (`ϵ == epsilon`): Constant to prevent division by zero
                         (tune for testing)
"""
Optimisers.@def struct YunAdam <: Optimisers.AbstractRule
  eta = 0.001
  beta = (0.9, 0.999)
  epsilon = 1e-8
end



Optimisers.init(o::YunAdam, x::AbstractArray{T}) where T = (zero(x), zero(x), beta_clamp(o, T))

function beta_clamp(o::YunAdam, T::Type)
    return (
        T.(o.beta[1]) == one(T) ? prevfloat(prevfloat(one(T))) : T.(o.beta[1]),
        T.(o.beta[2]) == one(T) ? prevfloat(one(T)) : T.(o.beta[2])
    )
end

function Optimisers.apply!(o::YunAdam, state, x::AbstractArray{T}, dx) where T
  η, β, ϵ = T.(o.eta) == zero(T) ? floatmin(T) : T.(o.eta),
            beta_clamp(o, T),
            T.(o.epsilon) == zero(T) ? floatmin(T) : T.(o.epsilon)
  mt, vt, βt = state

  Optimisers.@.. mt = β[1] * mt + (1 - β[1]) * dx
  Optimisers.@.. vt = β[2] * vt + (1 - β[2]) * abs2(dx)
  dx′ = Optimisers.@lazy mt / (1 - βt[1]) / (sqrt(max(vt / (1 - βt[2]), ϵ))) * η

  return (mt, vt, βt .* β), dx′
end
