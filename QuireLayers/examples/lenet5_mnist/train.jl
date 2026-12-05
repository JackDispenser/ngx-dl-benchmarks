# Train two replicas of a model from models.jl on MNIST and compare them: one built from Lux
# layers only ("no quire"), the other with QuireLayers' quire layers in place of the Lux
# layers they have a counterpart for ("quire"). --model picks the model: LeNet-5 (the
# default) or one of two small network-in-network models.
#
# Usage, from the repository root:
#
#     julia examples/lenet5_mnist/train.jl [--name=value ...]
#
# The script activates its own environment (the Project.toml next to it) and installs any
# missing packages, so no --project flag is needed.
#
# Options:
#
#     --model=lenet5          lenet5, small-dropout-nin or small-batchnorm-nin (see
#                             models.jl)
#     --posit=32,2            posit type N,ES that both models run in, in every layer
#     --mixed-precision=none  posit type N,ES of an Optimisers.MixedPrecision master copy of
#                             the parameters and of the optimiser's state, e.g. 16,2. With
#                             none, the optimiser updates the parameters in the --posit
#                             type directly.
#     --epochs=3              passes over the training set
#     --batchsize=128
#     --lr=0.001              YunAdam learning rate
#     --train-samples=60000   train on the first n training images
#     --test-samples=10000    evaluate on the first n test images
#     --seed=0
#     --out=<this dir>/results.csv   per-epoch metrics for both models, rewritten every epoch
#
# The first run downloads MNIST (about 11 MB) through MLDatasets.
#
# Both models run entirely in the --posit type: images, parameters, states, activations and
# gradients. They differ only in the layers QuireLayers has a quire version of (Conv,
# MeanPool, GlobalMeanPool, BatchNorm, Dense): the Lux layers round after every multiply and
# every add, while the quire layers accumulate each sum exactly in a quire and round once.
# Dropout, FlattenLayer and softmax are the same in both. The models start from identical
# parameters and states and see the same minibatches in the same order, and in
# SmallDropoutNIN both drop the same entries.
#
# The loss is the cross-entropy, computed in Float64 from the posit outputs of the model
# (widening a posit of up to 32 bits to Float64 is exact), and its gradient is rounded to the
# posit type as it re-enters the model. LeNet-5 outputs logits. The NIN models end in a
# softmax, computed in the --posit type, so they output probabilities and their loss is
# the cross-entropy of those probabilities.
#
# The optimiser is YunAdam (yun_adam.jl), Adam modified after Yun (2023) to stay stable in
# low precision. It keeps β₁ and β₂ below 1 in the parameter type (in an 8-bit posit
# β₂ = 0.999 rounds to 1, which makes plain Adam divide by zero) and floors the
# second-moment estimate at ϵ instead of adding ϵ. Without --mixed-precision its state and
# constants are in the --posit type. A --mixed-precision master type must be a posit wider
# than --posit: UniversalNumbers promotes mixed posit/Float32 arithmetic to the posit type,
# so with a Float32 master copy part of the optimiser's arithmetic would still happen in the
# narrow posit.
#
# Before training, precision_check.jl runs a minibatch through each model layer by layer,
# forward and backward, then one training step and a forward pass in test mode. It stops
# the script if any layer's output, any gradient, any updated parameter or any state array
# is not in the --posit type.
#
# If the training loss becomes NaN or infinite, a warning is printed and training goes on.
#
# Run time: all arithmetic is software posit arithmetic from UniversalNumbers, most of it in
# the convolutions, and runs on one thread. Measured per image and per model for LeNet-5:
#
#                   training step   test forward pass   one full epoch, both models
#     Posit{8,2}    ~37 ms          ~13 ms              ~75 min training + ~4 min test
#     Posit{32,2}   ~300 ms         ~115 ms             ~10 h training + ~40 min test
#
# These figures were measured when both models used Lux's Conv. In the quire model, QuireConv
# is about twice as slow as Conv at Posit{8,2} (8-bit posit arithmetic is a table lookup, a
# quire accumulation is not) and about as fast at Posit{32,2}.
#
# The NIN models do about twice LeNet-5's multiply-adds. Measured per image on 256 training
# and 200 test images at Posit{8,2} with --mixed-precision=16,2 (LeNet-5: ~54 ms and ~66 ms
# per training step, ~13 ms and ~25 ms per test image, without and with quire layers):
#
#                         training step         test forward pass
#                         no quire   quire      no quire   quire
#     SmallDropoutNIN     ~130 ms    ~100 ms    ~23 ms     ~41 ms
#     SmallBatchNormNIN   ~125 ms    ~140 ms    ~22 ms     ~57 ms
#
# so one full epoch of both models takes roughly 4 h of training and 12 min of testing.
#
# Use --train-samples and --test-samples for shorter runs; progress and an estimate of the
# time left are printed every minute.

import Pkg
Pkg.activate(@__DIR__; io=devnull)
Pkg.instantiate()

using ChainRulesCore: ChainRulesCore, NoTangent, unthunk
using Lux: Lux, AutoZygote, CrossEntropyLoss, Training
using MLDatasets: MNIST
using Optimisers: MixedPrecision
using Printf: @printf, @sprintf
using Random: Xoshiro, randperm
using UniversalNumbers: Posit
using Zygote: Zygote  # loads Lux's Zygote backend for AutoZygote

include("models.jl")
include("yun_adam.jl")
include("precision_check.jl")

const DEFAULTS = (
    model="lenet5",
    posit="32,2",
    mixed_precision="none",
    epochs=3,
    batchsize=128,
    lr=1e-3,
    train_samples=60_000,
    test_samples=10_000,
    seed=0,
    out=joinpath(@__DIR__, "results.csv"),
)

function parse_args(args)
    opts = Dict{Symbol,Any}(pairs(DEFAULTS))
    for arg in args
        m = match(r"^--([a-z-]+)=(.+)$", arg)
        m === nothing && error("unrecognised argument $(repr(arg)); expected --name=value")
        key = Symbol(replace(m[1], '-' => '_'))
        haskey(DEFAULTS, key) || error("unknown option --$(m[1])")
        default = DEFAULTS[key]
        opts[key] = default isa AbstractString ? String(m[2]) : parse(typeof(default), m[2])
    end
    return NamedTuple{keys(DEFAULTS)}(Tuple(opts[k] for k in keys(DEFAULTS)))
end

# "N,ES" -> the concrete posit type, e.g. Posit{8,2,UInt8}, and its name "Posit{8,2}".
function parse_posit(option, s)
    m = match(r"^(\d+),(\d+)$", s)
    m === nothing && error("--$option must be N,ES, for example 16,2; got $(repr(s))")
    N, ES = parse(Int, m[1]), parse(Int, m[2])
    return typeof(zero(Posit{N,ES})), "Posit{$N,$ES}"
end

nbits(::Type{<:Posit{N}}) where {N} = N

# The first n images of a split, as 28×28×1×n arrays of T, with labels 0–9.
function load_mnist(::Type{T}, split, n) where {T}
    data = MNIST(; split)
    1 <= n <= length(data.targets) ||
        error("asked for $n $split images; MNIST has $(length(data.targets))")
    return T.(reshape(data.features[:, :, 1:n], 28, 28, 1, n)), data.targets[1:n]
end

onehot(labels) = Float32.((0:9) .== permutedims(labels))

# Widen posit outputs to Float64 for the loss (exact up to 32 bits), and round the loss
# gradient back to the posit type on the way into the model.
widen(ŷ::AbstractArray{<:Posit}) = Float64.(ŷ)
function ChainRulesCore.rrule(::typeof(widen), ŷ::AbstractArray{T}) where {T<:Posit}
    widen_pullback(Δ) = (NoTangent(), T.(unthunk(Δ)))
    return widen(ŷ), widen_pullback
end

# The cross-entropy for a model whose outputs (`MODELS[name].output`) are logits or
# probabilities.
function loss_function(output::Symbol)
    output === :logits && return CrossEntropyLoss(; logits=Val(true))
    output === :probabilities && return CrossEntropyLoss(; logits=Val(false))
    error("unknown model output $(repr(output)); expected :logits or :probabilities")
end

predicted_digits(outputs) = vec(getindex.(argmax(outputs; dims=1), 1)) .- 1

# The objective for Lux's training API, with the loss `lossfn`.
function objective(lossfn)
    return function (model, ps, st, (x, y))
        ŷ, st = model(x, ps, st)
        outputs = widen(ŷ)
        return lossfn(outputs, y), st, (; outputs)
    end
end

function duration(seconds)
    seconds < 90 && return @sprintf("%.1f s", seconds)
    minutes = round(Int, seconds / 60)
    minutes < 90 && return "$minutes min"
    return "$(minutes ÷ 60) h $(minutes % 60) min"
end

# One pass over `order`. Loss and accuracy are running values over the epoch, read from the
# same forward passes that produce the gradients.
function train_epoch!(ts, obj, x, labels, order, batchsize, name)
    loss_sum, correct, warned = 0.0, 0, false
    nbatches = cld(length(order), batchsize)
    t0 = last_report = time()
    for (b, idx) in enumerate(Iterators.partition(order, batchsize))
        data = (x[:, :, :, idx], onehot(labels[idx]))
        _, loss, stats, ts = Training.single_train_step!(AutoZygote(), obj, data, ts)
        if !isfinite(loss) && !warned
            println("    warning: $name: the training loss is $loss at batch $b/$nbatches; ",
                "continuing")
            flush(stdout)
            warned = true
        end
        loss_sum += loss * length(idx)
        correct += count(predicted_digits(stats.outputs) .== labels[idx])
        if time() - last_report > 60 && b < nbatches
            last_report = time()
            elapsed = last_report - t0
            println("    $name: batch $b/$nbatches, $(duration(elapsed)) elapsed, ",
                "about $(duration(elapsed * (nbatches - b) / b)) left")
            flush(stdout)
        end
    end
    n = length(order)
    return ts, (; loss=loss_sum / n, accuracy=correct / n, seconds=time() - t0)
end

function evaluate(model, ps, st, lossfn, x, labels; batchsize=500)
    t0 = time()
    st = Lux.testmode(st)
    loss_sum, predictions = 0.0, Int[]
    for idx in Iterators.partition(eachindex(labels), batchsize)
        outputs = widen(first(model(x[:, :, :, idx], ps, st)))
        loss_sum += lossfn(outputs, onehot(labels[idx])) * length(idx)
        append!(predictions, predicted_digits(outputs))
    end
    n = length(labels)
    accuracy = count(predictions .== labels) / n
    return (; loss=loss_sum / n, accuracy, predictions, seconds=time() - t0)
end

# Compile the training step and the forward pass outside the timed region.
function warm_up(model, ps, st, rule, lossfn, x, labels)
    ts = Training.TrainState(model, deepcopy(ps), st, rule)
    data = (x[:, :, :, 1:2], onehot(labels[1:2]))
    Training.single_train_step!(AutoZygote(), objective(lossfn), data, ts)
    evaluate(model, ps, st, lossfn, x[:, :, :, 1:2], labels[1:2])
    return nothing
end

# Fields containing a comma, such as "Posit{8,2}", are quoted.
csv_field(x) = (s = string(x); occursin(',', s) ? "\"$s\"" : s)

function write_csv(path, rows)
    open(path, "w") do io
        println(io, join(keys(first(rows)), ","))
        foreach(row -> println(io, join(map(csv_field, values(row)), ",")), rows)
    end
end

pct(x) = @sprintf("%.2f%%", 100x)

function main(args=ARGS)
    opts = parse_args(args)
    opts.epochs >= 1 && opts.batchsize >= 1 || error("--epochs and --batchsize must be positive")
    haskey(MODELS, opts.model) || error("unknown --model=$(opts.model); expected one of ",
        join(sort!(collect(keys(MODELS))), ", "))
    spec = MODELS[opts.model]
    lossfn = loss_function(spec.output)
    obj = objective(lossfn)
    P, posit_name = parse_posit("posit", opts.posit)
    if opts.mixed_precision == "none"
        rule, master_name = YunAdam(opts.lr), posit_name
        optimiser_name = "YunAdam(lr = $(opts.lr)) in $posit_name"
    else
        M, master_name = parse_posit("mixed-precision", opts.mixed_precision)
        nbits(M) > nbits(P) ||
            error("--mixed-precision must be a wider posit than --posit ($posit_name)")
        rule = MixedPrecision(M, YunAdam(opts.lr))
        optimiser_name = "MixedPrecision($master_name, YunAdam(lr = $(opts.lr)))"
    end
    get!(ENV, "DATADEPS_ALWAYS_ACCEPT", "true")  # let MLDatasets download MNIST unprompted

    names = (:dense, :quire)
    short = Dict(:dense => "no quire", :quire => "quire")
    labels = Dict(name => "$(short[name]) ($posit_name)" for name in names)
    models = Dict(:dense => spec.no_quire(), :quire => spec.quire(P))
    setups = Dict(names .=> map(names) do name
        ps, st = Lux.setup(Xoshiro(opts.seed), models[name])  # same seed for both
        return to_eltype(P, ps), to_eltype(P, st)
    end)
    layers = Dict(name => flat_layers(models[name], setups[name]...) for name in names)
    map(l -> l.path, layers[:dense]) == map(l -> l.path, layers[:quire]) ||
        error("the models' layouts differ")
    setups[:dense][1] == setups[:quire][1] || error("the models' initial parameters differ")
    setups[:dense][2] == setups[:quire][2] || error("the models' initial states differ")

    # BatchNorm cannot train on a batch of one image, which the last minibatch of an epoch
    # would be.
    has_batchnorm = any(l -> l.layer isa BatchNorm, layers[:dense])
    has_batchnorm && opts.train_samples % opts.batchsize == 1 &&
        error("--model=$(opts.model) has BatchNorm, which cannot train on the last ",
            "minibatch of one image that --train-samples=$(opts.train_samples) and ",
            "--batchsize=$(opts.batchsize) leave")

    x_train, y_train = load_mnist(P, :train, opts.train_samples)
    x_test, y_test = load_mnist(P, :test, opts.test_samples)

    for name in names  # see precision_check.jl
        problems = precision_problems(
            models[name], setups[name]..., rule, lossfn, x_train[:, :, :, 1:2], y_train[1:2], P
        )
        isempty(problems) || error(labels[name], " does not run entirely in ", posit_name,
            ":\n  ", join(problems, "\n  "))
    end

    # Which layers the quire model swaps for quire layers, and which both models share.
    kinds = unique(zip(
        map(l -> layer_name(l.layer), layers[:dense]),
        map(l -> layer_name(l.layer), layers[:quire]),
    ))
    swapped = join(("$a → $b" for (a, b) in kinds if a != b), ", ")
    shared = join((a for (a, b) in kinds if a == b), ", ")
    # Parameters per kind of layer, in the order the layers run.
    nparams = Lux.parameterlength(models[:dense])
    counted = filter(l -> Lux.parameterlength(l.layer) > 0, layers[:dense])
    breakdown = join(map(unique(l -> layer_name(l.layer), counted)) do first_of_kind
        kind = layer_name(first_of_kind.layer)
        n = sum(l -> layer_name(l.layer) == kind ? Lux.parameterlength(l.layer) : 0, counted)
        return "$kind $n"
    end, ", ")

    println("$(spec.title) on MNIST in $posit_name, without and with quire layers")
    println("  quire layers in place of Lux layers: $swapped")
    isempty(shared) || println("  the same in both models: $shared")
    println("  training images: $(opts.train_samples), test images: $(opts.test_samples)")
    println("  epochs: $(opts.epochs), batch size: $(opts.batchsize), seed: $(opts.seed)")
    println("  optimiser: $optimiser_name")
    println("  loss: cross-entropy of the model's ", String(spec.output), ", in Float64")
    println("  parameters per model: $nparams ($breakdown)")
    println("  both models start from the same parameters and states and see the same ",
        "minibatches")
    println("  precision check passed: in both models every layer's output and gradients, ",
        "the parameters and states after a training step, and every layer's output in ",
        "test mode are $posit_name")
    println()
    flush(stdout)

    for name in names
        warm_up(models[name], setups[name]..., rule, lossfn, x_train, y_train)
    end

    tstates = Dict(
        name => Training.TrainState(models[name], setups[name]..., rule) for name in names
    )
    order_rng = Xoshiro(opts.seed + 1)
    history = NamedTuple[]
    results = Dict{Symbol,Any}()

    @printf("%5s  %-24s %10s %10s %10s %10s %12s\n",
        "epoch", "model", "train loss", "train acc", "test loss", "test acc", "train time")
    for epoch in 1:opts.epochs
        order = randperm(order_rng, opts.train_samples)  # shared by both models
        for name in names
            tstates[name], train = train_epoch!(
                tstates[name], obj, x_train, y_train, order, opts.batchsize, labels[name]
            )
            ts = tstates[name]
            test = evaluate(ts.model, ts.parameters, ts.states, lossfn, x_test, y_test)
            results[name] = (; train, test)
            @printf("%5d  %-24s %10.4f %10s %10.4f %10s %12s\n", epoch, labels[name],
                train.loss, pct(train.accuracy), test.loss, pct(test.accuracy),
                duration(train.seconds))
            flush(stdout)
            push!(history, (; epoch, architecture=opts.model, model=String(name),
                posit=posit_name, master_weights=master_name,
                train_loss=train.loss, train_accuracy=train.accuracy,
                test_loss=test.loss, test_accuracy=test.accuracy,
                train_seconds=train.seconds, test_seconds=test.seconds))
        end
        write_csv(opts.out, history)
    end

    dense, quire = results[:dense], results[:quire]
    pd, pq = dense.test.predictions, quire.test.predictions
    disagree = findall(pd .!= pq)
    println()
    println("Final comparison after $(opts.epochs) epoch(s) on $(opts.test_samples) test images")
    @printf("  %-23s %24s %24s %12s\n", "", labels[:dense], labels[:quire], "difference")
    @printf("  %-23s %24s %24s %+9.2f pp\n", "test accuracy",
        pct(dense.test.accuracy), pct(quire.test.accuracy),
        100 * (quire.test.accuracy - dense.test.accuracy))
    @printf("  %-23s %24.4f %24.4f %+12.2e\n", "test loss",
        dense.test.loss, quire.test.loss, quire.test.loss - dense.test.loss)
    @printf("  %-23s %24.4f %24.4f %+12.2e\n", "train loss (last epoch)",
        dense.train.loss, quire.train.loss, quire.train.loss - dense.train.loss)
    @printf("  %-23s %24s %24s %11.2f×\n", "train time (last epoch)",
        duration(dense.train.seconds), duration(quire.train.seconds),
        quire.train.seconds / dense.train.seconds)
    println("  The models predict the same digit for ",
        pct(1 - length(disagree) / length(pd)), " of test images.")
    if !isempty(disagree)
        println("  On the $(length(disagree)) where they differ, the model without quire ",
            "layers is right on ", count(pd[disagree] .== y_test[disagree]),
            " and the model with them on ", count(pq[disagree] .== y_test[disagree]), ".")
    end
    println("Per-epoch metrics written to $(opts.out)")
    return history
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
