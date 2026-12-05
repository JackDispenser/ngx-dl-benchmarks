#=
  Times one training step in a posit format, with and without quire layers.

  For each model/dataset pair (by default the seven from the README), the model is built
  twice from model_definitions.jl: from Lux's layers, which round after every multiply and
  every add, and from QuireLayers' quire layers, which accumulate each sum exactly and round
  once. Each is then timed on the same training step that run_benchmark.jl repeats: the
  forward pass, the backward pass and the optimiser update on one minibatch
  (`Training.single_train_step!` with Zygote, WeightDecay + YunAdam, the model's loss), with
  the same data normalisation, batch size and seed. The weight-update and finiteness checks
  run_benchmark.jl does around each step are not part of the step and are not timed.

  Usage, from the repository root:

      julia src/quire_step_timing.jl [--pairs=readme] [--posit=8,2] [--samples=3]
                                     [--batch-size=64] [--seed=0] [--out=...]

  Both models start from the same initial parameters (QuireLayers initialises each layer as
  its Lux counterpart does, then rounds to the posit type) and see the same minibatches. The
  first step of each model (step 0) compiles it, on two images, and is reported separately;
  then `--samples` full-batch steps of each model are timed, alternating between the two
  models so drift in machine load affects both alike, with a garbage collection before each
  timed step. The summary's epoch estimate is the median step time times the number of
  minibatches in the training set (it leaves out the per-epoch accuracy evaluation).

  Output: one row per step in `<out>.csv` and one row per model in `<out>_summary.csv`,
  rewritten after each pair, and a summary table on stdout.
=#
import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
Pkg.instantiate()

using ArgParse
using Lux, UniversalNumbers, MLDatasets, OneHotArrays, Statistics
using Random, WeightInitializers, Optimisers, Zygote, MLUtils
using Printf, CSV, DataFrames

include("model_definitions.jl")
include("utilities.jl")
include("typeminmaxsupport.jl")

ENV["DATADEPS_ALWAYS_ACCEPT"] = "true"

const README_PAIRS = "lenet5:mnist,smalldropoutnin:emnistbalanced,smallbatchnormnin:emnistbalanced," *
                     "tinyresnet:cifar10,tinysqueezenet:cifar10,microscopicvit:svhn2,chimera:fashionmnist"

# Model constructors and losses, as in run_benchmark.jl's MODEL_TYPES
const MODELS = Dict(
    "lenet5"            => (LeNet5,            Lux.CrossEntropyLoss()),
    "smalldropoutnin"   => (SmallDropoutNIN,   Lux.CrossEntropyLoss()),
    "smallbatchnormnin" => (SmallBatchNormNIN, Lux.CrossEntropyLoss()),
    "tinyresnet"        => (TinyResNet,        Lux.CrossEntropyLoss(logits = true)),
    "tinysqueezenet"    => (TinySqueezeNet,    Lux.CrossEntropyLoss(logits = true)),
    "microscopicvit"    => (MicroscopicVit,    Lux.CrossEntropyLoss(logits = true)),
    "chimera"           => (Chimera,           Lux.CrossEntropyLoss(logits = true)),
)

# Training splits only: a training step never touches the test set
const DATASETS = Dict(
    "mnist"          => () -> MNIST(split = :train),
    "fashionmnist"   => () -> FashionMNIST(split = :train),
    "emnistbalanced" => () -> EMNIST(:balanced, split = :train),
    "cifar10"        => () -> CIFAR10(split = :train),
    "svhn2"          => () -> SVHN2(split = :train),
)

const VARIANTS = ("standard", "quire")

function parse_cmdline_args()
    s = ArgParseSettings()
    @add_arg_table s begin
        "--pairs"
        help = "Comma-separated model:dataset pairs, or \"readme\" for the seven pairs in the README"
        default = "readme"

        "--posit"
        help = "Posit type N,ES (it must have a quire in UniversalNumbers)"
        default = "8,2"

        "--samples"
        help = "Timed steps per model, after the first (compiling) step"
        arg_type = Int
        default = 3

        "--batch-size"
        help = "Batch size"
        arg_type = Int
        default = 64

        "--seed"
        help = "Seed for the initial parameters and the minibatch order"
        arg_type = Int
        default = 0

        "--out"
        help = "Output path without extension (default: results/quire_step_timing_posit<N>_<ES>)"
        default = ""
    end
    return parse_args(s)
end

# The training split, normalised per channel as run_benchmark.jl's load_dataset does
function training_set(dataset::String)
    x, labels = DATASETS[dataset]()[:]
    ndims(x) == 3 && (x = reshape(x, size(x, 1), size(x, 2), 1, :))
    for c in axes(x, 3)
        xc = view(x, :, :, c, :)
        μ, σ = mean(xc), std(xc)
        σ == 0 && (σ = one(σ))
        xc .= (xc .- μ) ./ σ
    end
    return x, onehotbatch(labels, sort(unique(labels)))
end

function time_pair(model_name, dataset_name, data, T; batch_size, samples, seed)
    build, loss = MODELS[model_name]
    x, y = data
    adaptor = Lux.LuxEltypeAdaptor{T}()
    rule = OptimiserChain(WeightDecay(0.001), YunAdam(; eta = 0.001, epsilon = 1e-4))   # as obtain_optimizer

    loader = DataLoader((x, y); batchsize = batch_size, shuffle = true, rng = Xoshiro(seed))
    batches = [(adaptor(bx), by) for (bx, by) in Iterators.take(loader, samples + 1)]

    models = build(size(y, 1), size(x, 3), T)          # [standard, quire]
    function train_state(m)
        ps, st = LuxCore.setup(Xoshiro(seed), m)
        return Training.TrainState(m, adaptor(ps), adaptor(st), rule)
    end
    train_states = Any[train_state(m) for m in models]

    # Step 0 compiles the step. Compiled code depends on the element types only, not on the
    # batch size, so it runs on the first two images of the first minibatch to save time.
    bx, by = batches[1]
    batches[1] = (bx[:, :, :, 1:2], by[:, 1:2])

    rows = NamedTuple[]
    function timed_step!(v, step)
        batch = batches[step + 1]
        GC.gc()
        t = @timed Training.single_train_step!(AutoZygote(), loss, batch, train_states[v])
        _, step_loss, _, train_states[v] = t.value
        push!(rows, (model = model_name, dataset = dataset_name, posit = string(T),
                     batch_size = size(batch[2], 2), variant = VARIANTS[v], step = step,
                     seconds = t.time, gc_seconds = t.gctime, allocated_mib = t.bytes / 2^20,
                     loss = Float64(step_loss)))
        @printf("  %-8s step %d: %8.3f s  (gc %.3f s, %.1f MiB allocated, loss %.4f)%s\n",
                VARIANTS[v], step, t.time, t.gctime, t.bytes / 2^20, Float64(step_loss),
                step == 0 ? "  [2 images, includes compilation]" : "")
        flush(stdout)
    end

    for v in eachindex(VARIANTS)
        timed_step!(v, 0)
    end
    for step in 1:samples
        for v in (isodd(step) ? (1, 2) : (2, 1))      # alternate which model goes first
            timed_step!(v, step)
        end
    end

    for v in eachindex(VARIANTS)
        type_test(train_states[v].parameters, T) ||
            println("  WARNING: $(VARIANTS[v]) parameters are no longer all $T after training")
        all(r -> isfinite(r.loss), filter(r -> r.variant == VARIANTS[v], rows)) ||
            println("  WARNING: $(VARIANTS[v]) produced a non-finite loss")
    end
    return rows
end

function summarise(steps::DataFrame, n_train::Dict{String, Int})
    out = NamedTuple[]
    for g in groupby(steps, [:model, :dataset], sort = false)
        timed = filter(r -> r.step > 0, g)
        med = Dict(v => median(timed[timed.variant .== v, :seconds]) for v in VARIANTS)
        for v in VARIANTS
            t = timed[timed.variant .== v, :]
            batch_size = first(t.batch_size)
            steps_per_epoch = cld(n_train[first(g.dataset)], batch_size)
            push!(out, (model = first(g.model), dataset = first(g.dataset), posit = first(g.posit),
                         batch_size = batch_size, variant = v, samples = nrow(t),
                         compile_step_seconds = only(g[(g.variant .== v) .& (g.step .== 0), :seconds]),
                         min_seconds = minimum(t.seconds), median_seconds = med[v],
                         max_seconds = maximum(t.seconds),
                         median_ms_per_image = 1000 * med[v] / batch_size,
                         median_gc_seconds = median(t.gc_seconds),
                         median_allocated_mib = median(t.allocated_mib),
                         quire_over_standard = med["quire"] / med["standard"],
                         est_epoch_hours = med[v] * steps_per_epoch / 3600))
        end
    end
    return DataFrame(out)
end

function main()
    args = parse_cmdline_args()
    N, ES = parse.(Int, split(args["posit"], ","))
    T = QuireLayers.posit_type(Posit{N, ES})
    pair_spec = args["pairs"] == "readme" ? README_PAIRS : args["pairs"]
    pairs = [Tuple(String.(split(p, ":"))) for p in split(pair_spec, ",")]
    for (m, d) in pairs
        haskey(MODELS, m) || error("Unknown model: $m. Valid options: $(join(keys(MODELS), ", "))")
        haskey(DATASETS, d) || error("Unknown dataset: $d. Valid options: $(join(keys(DATASETS), ", "))")
    end
    out = isempty(args["out"]) ?
          joinpath(dirname(@__DIR__), "results", "quire_step_timing_posit$(N)_$(ES)") : args["out"]
    mkpath(dirname(out))

    println("Training-step timing: $T, standard layers vs quire layers")
    println("Julia $(VERSION), $(Threads.nthreads()) thread(s), $(Sys.cpu_info()[1].model)")
    println("Batch size $(args["batch-size"]), $(args["samples"]) timed steps per model, seed $(args["seed"])")
    flush(stdout)

    rows = NamedTuple[]
    n_train = Dict{String, Int}()
    cached = ("", nothing)
    for (m, d) in pairs
        if first(cached) != d
            cached = (d, nothing); GC.gc()
            t = @elapsed cached = (d, training_set(d))
            println("\nLoaded $d training set in $(round(t; digits = 1)) s: $(size(last(cached)[1]))")
        end
        n_train[d] = size(last(cached)[1], 4)
        println("\n[$m/$d]")
        flush(stdout)
        append!(rows, time_pair(m, d, last(cached), T; batch_size = args["batch-size"],
                                samples = args["samples"], seed = args["seed"]))
        steps = DataFrame(rows)
        CSV.write(out * ".csv", steps)
        CSV.write(out * "_summary.csv", summarise(steps, n_train))
    end

    summary = summarise(DataFrame(rows), n_train)
    println("\nMedian training-step time, $T, batch size $(args["batch-size"]):\n")
    @printf("%-34s %12s %12s %10s %16s %16s\n", "model/dataset", "standard (s)", "quire (s)",
            "quire/std", "std epoch (h)", "quire epoch (h)")
    for g in groupby(summary, [:model, :dataset], sort = false)
        s, q = g[g.variant .== "standard", :], g[g.variant .== "quire", :]
        @printf("%-34s %12.3f %12.3f %9.2fx %16.2f %16.2f\n", "$(first(g.model))/$(first(g.dataset))",
                only(s.median_seconds), only(q.median_seconds), only(q.quire_over_standard),
                only(s.est_epoch_hours), only(q.est_epoch_hours))
    end
    println("\nPer-step rows: $out.csv\nSummary: $(out)_summary.csv")
end

main()
