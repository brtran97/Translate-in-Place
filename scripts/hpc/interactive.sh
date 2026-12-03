#!/usr/bin/env bash
# Interactive GPU shell for debugging (courses-gpu partition).
# Exit when done: the class shares the GPUs, and RC's IdleBot warns after 15 min of an idle GPU and cancels at 1 h.
#     bash scripts/hpc/interactive.sh [time, default 01:00:00]
# Then inside: source scripts/hpc/config.sh && activate_env   (then use "$PY" or python)
set -euo pipefail
source "$(dirname "$0")/config.sh"
opts=(--partition="$INTERACTIVE_PARTITION" --gres=gpu:1 --cpus-per-task=4 --mem="$COURSE_GPU_MEM" --time="${1:-01:00:00}")
[[ -n "$ACCOUNT" ]] && opts+=(--account="$ACCOUNT")
exec srun "${opts[@]}" --pty bash
