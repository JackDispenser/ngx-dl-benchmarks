#!/bin/bash
#SBATCH --job-name=ngx-dl-bench
#SBATCH --partition=epyc
#SBATCH --array=0-6
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=11    # one per arithmetic format, plus the coordinating process
#SBATCH --mem=64G
#SBATCH --time=14-00:00:00
#SBATCH --output=slurm/logs/%x_%A_%a.out

# Runs the seven "Testing examples" from README.md on ARCSIM's Penobscot cluster as a job
# array: one array task per model/dataset pair, each training all the arithmetic formats in
# parallel, one Julia worker process (one core) per format, plus the coordinating process.
#
# Usage, from the repository root on the login node:
#   1. bash slurm/paper_benchmarks.sbatch setup   # once: install packages, download datasets
#   2. sbatch slurm/paper_benchmarks.sbatch        # all seven; --array=3,5 for some of them
#
# Setup runs on the login node because the ARCSIM wiki does not say whether compute nodes
# can reach the internet, and because tasks 1 and 2 both use EMNIST and would otherwise
# download it at the same time.
#
# Julia: Manifest.toml was resolved with Julia 1.12.6. The ARCSIM wiki lists no Julia
# module, so this uses juliaup's install in ~/.juliaup if there is one, else
# `module load julia`. To install juliaup:
#   curl -fsSL https://install.julialang.org | sh -s -- --yes
#   juliaup add 1.12.6 && juliaup default 1.12.6
#
# Time limit: 14 days is Penobscot's maximum (336 hours). Each format's time per epoch is
# printed to the task's log, so the limit can be lowered once the first epochs are in.
#
# Resuming: run_benchmark.jl checkpoints each format after every epoch. If a task reaches
# the time limit, resubmit only that task (sbatch --array=<task> ...) and it resumes from
# the last finished epoch. Do not resubmit a task that finished: a finished run deletes its
# checkpoints, so a rerun starts over and appends a second set of rows to
# results/<model>/<dataset>/testing_logs.csv.
#
# Partition: epyc nodes have 96 cores and 512 GB. On haswell (the default partition), only
# the 128 GB nodes can take --mem=64G. The memory figure is an estimate: check what a task
# used with `seff <jobid>_<task>` and adjust.

set -euo pipefail

ARITHMETIC=bf16,bf16+fp32,fp16+fp32,fp32,posit8_2,posit8_2+posit16_2,posit16_2,takum8,takum8+takum16,takum16

# Array task index -> model and dataset, in README order
BENCHMARKS=(
    "lenet5            mnist"           # 0
    "smalldropoutnin   emnistbalanced"  # 1
    "smallbatchnormnin emnistbalanced"  # 2
    "tinyresnet        cifar10"         # 3
    "tinysqueezenet    cifar10"         # 4
    "microscopicvit    svhn2"           # 5
    "chimera           fashionmnist"    # 6
)

# sbatch runs a copy of this script from SLURM's spool directory, so find the repository
# from the submission directory there, and from the script's own path in setup mode
if [ "${1:-}" = setup ]; then
    cd "$(dirname "$0")/.."
else
    cd "$SLURM_SUBMIT_DIR"
fi
if [ ! -f src/run_benchmark.jl ]; then
    echo "Run this from the repository root: sbatch slurm/paper_benchmarks.sbatch" >&2
    exit 1
fi

if [ -x "$HOME/.juliaup/bin/julia" ]; then
    export PATH="$HOME/.juliaup/bin:$PATH"
fi
command -v julia >/dev/null 2>&1 || module load julia 2>/dev/null || true
if ! command -v julia >/dev/null 2>&1; then
    echo "julia not found: install it with juliaup (see the comments at the top)" >&2
    exit 1
fi
julia --version

# MLDatasets asks before downloading a dataset; a batch job cannot answer
export DATADEPS_ALWAYS_ACCEPT=true

if [ "${1:-}" = setup ]; then
    mkdir -p slurm/logs   # sbatch does not create the --output directory
    julia --project=. -e '
        using Pkg
        Pkg.instantiate()
        Pkg.precompile()
        using MLDatasets
        for D in (MNIST, FashionMNIST, CIFAR10, SVHN2)
            D(split = :train); D(split = :test)
        end
        EMNIST(:balanced, split = :train); EMNIST(:balanced, split = :test)
    '
    echo "Setup done. Submit the benchmarks with: sbatch slurm/paper_benchmarks.sbatch"
    exit 0
fi

read -r MODEL DATASET <<< "${BENCHMARKS[$SLURM_ARRAY_TASK_ID]}"
# One worker per format, within the job's CPUs (run_benchmark.jl's default counts the node's)
FORMATS=$(tr ',' '\n' <<< "$ARITHMETIC" | wc -l)
WORKERS=$(( FORMATS < SLURM_CPUS_PER_TASK - 1 ? FORMATS : SLURM_CPUS_PER_TASK - 1 ))
echo "Task $SLURM_ARRAY_TASK_ID: $MODEL on $DATASET, $FORMATS formats on $WORKERS workers, node $(hostname)"

julia --project=. src/run_benchmark.jl \
    --arithmetic="$ARITHMETIC" \
    --model="$MODEL" \
    --dataset="$DATASET" \
    --workers="$WORKERS"
