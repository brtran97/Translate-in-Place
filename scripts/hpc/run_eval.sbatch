#!/usr/bin/env bash
# Exp. 1: run_eval for several inpainting configs, back to back in ONE job, so every condition
# runs on the same GPU (CLAUDE.md: one GPU type per experiment). Exp. 1 evaluation is pinned to
# P100 (decision log E1-14), so later runs (stage 2) stay comparable. Submit through submit.sh:
#     bash scripts/hpc/submit.sh --short --gpu p100 scripts/hpc/run_eval.sbatch --limit 3 --suffix _cuda_smoke configs/inpainting/{white_fill,telea,big_lama,community_lama}.yaml
#     bash scripts/hpc/submit.sh --gpu p100 scripts/hpc/run_eval.sbatch \
#         configs/inpainting/white_fill.yaml configs/inpainting/telea.yaml \
#         configs/inpainting/big_lama.yaml configs/inpainting/community_lama.yaml
# Options (before the configs):
#   --limit N     first N samples only
#   --suffix S    run name = <config file stem><S> (default: no suffix)
#   --overwrite   replace earlier runs of the same name
# Results go to results/inpainting/<run name>/. Then compare them with src.experiments.inpainting.compare.
#SBATCH --job-name=tip-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/hpc/config.sh
activate_env
export PYTHONUNBUFFERED=1

limit=(); suffix=""; overwrite=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --limit) limit=(--limit "${2:?--limit needs a number}"); shift 2 ;;
        --suffix) suffix="${2:?--suffix needs a value}"; shift 2 ;;
        --overwrite) overwrite=(--overwrite); shift ;;
        --) shift; break ;;
        -*) echo "unknown option $1" >&2; exit 2 ;;
        *) break ;;
    esac
done
[[ $# -gt 0 ]] || { echo "usage: run_eval.sbatch [--limit N] [--suffix S] [--overwrite] config.yaml..." >&2; exit 2; }
for cfg in "$@"; do [[ -f "$cfg" ]] || { echo "no such config: $cfg" >&2; exit 2; }; done

echo "job $SLURM_JOB_ID on $(hostname) | partition $SLURM_JOB_PARTITION | $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| GPU', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
echo "commit $(git rev-parse HEAD)"

for cfg in "$@"; do
    name="$(basename "$cfg" .yaml)$suffix"
    echo "=== $cfg -> results/inpainting/$name | $(date)"
    "$PY" -m src.experiments.inpainting.run_eval --config "$cfg" --device cuda --run-name "$name" \
        ${limit[@]+"${limit[@]}"} ${overwrite[@]+"${overwrite[@]}"}
done
echo "finished $(date)"
