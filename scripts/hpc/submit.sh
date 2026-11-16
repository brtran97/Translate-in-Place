#!/usr/bin/env bash
# Submit a job script with the account/partition from config.sh.
#     bash scripts/hpc/submit.sh [--short] scripts/hpc/run_pipeline.sbatch [args for the job...]
# --short uses the gpu-short partition (up to 2 h, higher priority): good for --debug runs.
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$REPO_DIR"
partition="$GPU_PARTITION"
if [[ "${1:-}" == "--short" ]]; then partition="$SHORT_PARTITION"; shift; fi
job="${1:?usage: submit.sh [--short] <job.sbatch> [args...]}"; shift
mkdir -p logs
opts=(--partition="$partition")
[[ -n "$ACCOUNT" ]] && opts+=(--account="$ACCOUNT")
[[ -n "$GPU_TYPE" ]] && opts+=(--gres="gpu:$GPU_TYPE:1")
[[ "$partition" == "$SHORT_PARTITION" ]] && opts+=(--time=01:00:00)
sbatch "${opts[@]}" "$job" "$@"
