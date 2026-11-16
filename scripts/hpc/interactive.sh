#!/usr/bin/env bash
# Interactive GPU shell for debugging (gpu-interactive partition, 2 h max).
#     bash scripts/hpc/interactive.sh [time, default 01:00:00]
# Then inside: source scripts/hpc/config.sh && activate_env
set -euo pipefail
source "$(dirname "$0")/config.sh"
opts=(--partition="$INTERACTIVE_PARTITION" --gres=gpu:1 --cpus-per-task=4 --mem=32G --time="${1:-01:00:00}")
[[ -n "$ACCOUNT" ]] && opts+=(--account="$ACCOUNT")
exec srun "${opts[@]}" --pty bash
