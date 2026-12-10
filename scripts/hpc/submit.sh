#!/usr/bin/env bash
# Submit a job script with the account/partition from config.sh.
#     bash scripts/hpc/submit.sh [options] scripts/hpc/run_pipeline.sbatch [args for the job...]
#   --short        1 h time limit (good for --debug runs and benches); with --big it uses the gpu-short partition
#   --big TYPE     general "gpu" partition on a big GPU, TYPE = a100 or h200 (8 h max, often a long queue).
#                  Without it, jobs go to the course partition (courses-gpu: P100/V100, 24 h max).
#   --a100-80g     with --big a100: only the 80 GB A100 (one node; longer queue)
#   --gpu TYPE     course partition only: this GPU type (p100 or v100-sxm2), overriding GPU_TYPE.
#                  Exp. 1 evaluation runs always use --gpu p100 (decided 2026-12-08, decision log E1-14).
#   --mem SIZE     host memory, e.g. 32G. Without it the job script's own "#SBATCH --mem" applies; a script
#                  without one gets the partition default from config.sh (COURSE_GPU_MEM / BIG_GPU_MEM).
#   --time T       time limit, e.g. 08:00:00 (overrides the script's "#SBATCH --time" and --short's 1 h). Without
#                  it, --big defaults to 08:00:00 (gpu's maximum): a script's 24 h would be refused there.
#   --array SPEC   job array, e.g. 1-4%1 (a serial chain: each task resumes the previous one's checkpoint)
#   --test-only    ask Slurm for the estimated start; nothing is submitted
# Check the expected start first:  sbatch --test-only ... (or add --test-only here); scripts/hpc/gpu_wait.sh
# compares the candidate GPUs for a training job.
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$REPO_DIR"
short=0; big=""; a100_80=0; gpu_type="$GPU_TYPE"; mem=""; time_limit=""; array=""; extra=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --short) short=1; shift ;;
        --big) big="${2:?--big needs a GPU type, e.g. a100 or h200}"; shift 2 ;;
        --test-only) extra+=(--test-only); shift ;;
        --a100-80g) a100_80=1; shift ;;
        --gpu) gpu_type="${2:?--gpu needs a GPU type, e.g. p100}"; shift 2 ;;
        --mem) mem="${2:?--mem needs a size, e.g. 32G}"; shift 2 ;;
        --time) time_limit="${2:?--time needs a limit, e.g. 08:00:00}"; shift 2 ;;
        --array) array="${2:?--array needs a spec, e.g. 1-4%1}"; shift 2 ;;
        *) break ;;
    esac
done
job="${1:?usage: submit.sh [--short] [--gpu TYPE] [--big TYPE] [--mem SIZE] [--time T] [--array SPEC] [--test-only] <job.sbatch> [args...]}"; shift
[[ -f "$job" ]] || { echo "no such job script: $job" >&2; exit 2; }
if [[ -n "$big" && "$gpu_type" != "$GPU_TYPE" ]]; then
    echo "--gpu applies to the course partition; with --big the GPU type is the --big value" >&2; exit 2
fi
mkdir -p logs

if [[ -n "$big" ]]; then
    partition="$BIG_GPU_PARTITION"; [[ $short == 1 ]] && partition="$BIG_SHORT_PARTITION"
    gres="gpu:$big:1"; default_mem="$BIG_GPU_MEM"
    [[ $a100_80 == 1 ]] && extra+=(--constraint=a100@80g)
    [[ $short == 0 && -z "$time_limit" ]] && time_limit="08:00:00"
else
    partition="$GPU_PARTITION"; [[ $short == 1 ]] && partition="$SHORT_PARTITION"
    gres="gpu:1"; [[ -n "$gpu_type" ]] && gres="gpu:$gpu_type:1"; default_mem="$COURSE_GPU_MEM"
fi
[[ $short == 1 && -z "$time_limit" ]] && time_limit="01:00:00"
# Memory: --mem if given; else the script's own #SBATCH --mem; else the partition default.
if [[ -z "$mem" ]] && ! grep -qE '^#SBATCH[[:space:]]+--mem[= ]' "$job"; then mem="$default_mem"; fi
opts=(--partition="$partition" --account="$ACCOUNT" --gres="$gres" ${extra[@]+"${extra[@]}"})
[[ -n "$mem" ]] && opts+=(--mem="$mem")
[[ -n "$time_limit" ]] && opts+=(--time="$time_limit")
[[ -n "$array" ]] && opts+=(--array="$array")
echo "sbatch ${opts[*]} $job $*"
sbatch "${opts[@]}" "$job" "$@"
