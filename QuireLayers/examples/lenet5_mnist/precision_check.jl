# Layer-by-layer check that a model trains entirely in one number type.
#
# A layer computing in a different type from the rest of the model need not fail or warn:
# Lux layers compute in whatever type their input and parameters promote to, and the quire
# layers accept parameters of any type and round them to their own posit. One such layer
# silently changes what the experiment measures, so train.jl runs this check on both models
# before training and stops if anything is not in the --posit type.
#
# Uses `objective`, `widen` and `onehot` from train.jl, and `flat_layers` and `layer_name`
# from models.jl.

"""
    precision_problems(model::Chain, ps, st, rule, lossfn, x, labels, T) -> Vector{String}

Run the minibatch `(x, labels)` through `model` one layer at a time and back again, with
nested `Chain`s expanded into their layers, and list every array whose element type is not
`T`:

  - forward: the input and each layer's output;
  - backward: the gradient of the loss `lossfn` for the model's outputs, then each layer's
    gradients for its input and for each of its parameters;
  - one training step with the optimiser `rule`: each updated parameter, and each array in
    the updated states (such as `BatchNorm`'s running statistics);
  - forward in test mode (`Lux.testmode`, as train.jl evaluates): each layer's output.

An empty list means the whole training step and evaluation run in `T`. Element types depend
on the code path, not on the values, so one minibatch stands for every training step.
"""
function precision_problems(model::Chain, ps, st, rule, lossfn, x, labels, ::Type{T}) where {T}
    problems = String[]
    check(what, a) = eltype(a) === T || push!(problems, "$what is $(eltype(a))")
    describe(l) = "$(l.path) ($(layer_name(l.layer)))"
    layers = flat_layers(model, ps, st)

    # Forward, one layer at a time, keeping each layer's pullback.
    check("the input", x)
    h, pullbacks = x, Any[]
    for l in layers
        h, back = Zygote.pullback((h, p) -> first(l.layer(h, p, l.st)), h, l.ps)
        check("$(describe(l)) output", h)
        push!(pullbacks, back)
    end

    # Backward, one layer at a time, from the loss as train.jl computes it.
    y = onehot(labels)
    _, loss_back = Zygote.pullback(ŷ -> lossfn(widen(ŷ), y), h)
    Δ = only(loss_back(1.0))
    check("the loss gradient for the model's outputs", Δ)
    for i in reverse(eachindex(layers))
        l = layers[i]
        Δ, Δps = pullbacks[i](Δ)
        check("$(describe(l)) input gradient", Δ)
        for (k, g) in pairs(something(Δps, (;)))
            g === nothing ? push!(problems, "$(describe(l)) $k has no gradient") :
                check("$(describe(l)) $k gradient", g)
        end
    end

    # One training step, on a copy of the parameters.
    ts = Training.TrainState(model, deepcopy(ps), st, rule)
    _, _, _, ts = Training.single_train_step!(AutoZygote(), objective(lossfn), (x, y), ts)
    for l in flat_layers(model, ts.parameters, ts.states)
        for (k, p) in pairs(l.ps)
            check("$(describe(l)) $k after an optimiser step", p)
        end
        for (k, s) in pairs(l.st)
            s isa AbstractArray && check("$(describe(l)) state $k after a training step", s)
        end
    end

    # Forward in test mode, from the states after the training step.
    h = x
    for l in flat_layers(model, ps, Lux.testmode(ts.states))
        h, _ = l.layer(h, l.ps, l.st)
        check("$(describe(l)) output in test mode", h)
    end
    return problems
end
