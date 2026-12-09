#!/usr/bin/env bash
# Submit a job script with the account/partition from config.sh.
#     bash scripts/hpc/submit.sh [--short] [--gpu TYPE] [--big TYPE] scripts/hpc/run_pipeline.sbatch [args for the job...]
#   --short       1 h time limit (good for --debug runs); with --big it uses the gpu-short partition
#   --big TYPE    general "gpu" partition on a big GPU, TYPE = a100 or h200 (8 h max, often a long queue).
#                 Without it, jobs go to the course partition (courses-gpu: P100/V100, 24 h max).
#   --a100-80g    with --big a100: only the 80 GB A100 (one node; longer queue)
#   --gpu TYPE    course partition only: this GPU type (p100 or v100-sxm2), overriding GPU_TYPE.
#                 Exp. 1 evaluation runs always use --gpu p100 (decided 2026-12-08, decision log E1-14).
# Check the expected start first:  sbatch --test-only ... (or add --test-only before the job script here)
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$REPO_DIR"
short=0; big=""; a100_80=0; gpu_type="$GPU_TYPE"; extra=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --short) short=1; shift ;;
        --big) big="${2:?--big needs a GPU type, e.g. a100 or h200}"; shift 2 ;;
        --test-only) extra+=(--test-only); shift ;;
        --a100-80g) a100_80=1; shift ;;
        --gpu) gpu_type="${2:?--gpu needs a GPU type, e.g. p100}"; shift 2 ;;
        *) break ;;
    esac
done
job="${1:?usage: submit.sh [--short] [--gpu TYPE] [--big TYPE] [--test-only] <job.sbatch> [args...]}"; shift
if [[ -n "$big" && "$gpu_type" != "$GPU_TYPE" ]]; then
    echo "--gpu applies to the course partition; with --big the GPU type is the --big value" >&2; exit 2
fi
mkdir -p logs

if [[ -n "$big" ]]; then
    partition="$BIG_GPU_PARTITION"; [[ $short == 1 ]] && partition="$BIG_SHORT_PARTITION"
    gres="gpu:$big:1"; mem="$BIG_GPU_MEM"
    [[ $a100_80 == 1 ]] && extra+=(--constraint=a100@80g)
else
    partition="$GPU_PARTITION"; [[ $short == 1 ]] && partition="$SHORT_PARTITION"
    gres="gpu:1"; [[ -n "$gpu_type" ]] && gres="gpu:$gpu_type:1"; mem="$COURSE_GPU_MEM"
fi
opts=(--partition="$partition" --account="$ACCOUNT" --gres="$gres" --mem="$mem" ${extra[@]+"${extra[@]}"})
[[ $short == 1 ]] && opts+=(--time=01:00:00)
echo "sbatch ${opts[*]} $job $*"
sbatch "${opts[@]}" "$job" "$@"
