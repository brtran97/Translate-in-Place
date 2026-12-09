#!/usr/bin/env bash
# Exp. 1: residual-text score on the frozen real-page set (configs/data/real_pages.csv) for several
# inpainting configs, back to back in ONE job, so every condition runs on the same GPU (E1-13) and
# reuses the cached input detection and OCR. Exp. 1 evaluation is pinned to P100 (E1-14). Submit
# through submit.sh:
#     bash scripts/hpc/submit.sh --short --gpu p100 scripts/hpc/run_real.sbatch --limit-per-dataset 2 --suffix _cuda_smoke \
#         configs/inpainting/telea.yaml configs/inpainting/big_lama.yaml configs/inpainting/community_lama.yaml
#     bash scripts/hpc/submit.sh --gpu p100 scripts/hpc/run_real.sbatch \
#         configs/inpainting/telea.yaml configs/inpainting/big_lama.yaml configs/inpainting/community_lama.yaml
# Options (before the configs):
#   --limit-per-dataset N   first N pages of each dataset only (smoke runs: covers both page sizes)
#   --suffix S              run name = <config stem>_real<S> (default: no suffix)
#   --overwrite             replace earlier runs of the same name
# Results go to results/inpainting/<run name>/. Then compare them with
#     python -m src.experiments.inpainting.real_pages compare --runs ... --out results/inpainting/stage1_real
#SBATCH --job-name=tip-real
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/hpc/config.sh
activate_env
export PYTHONUNBUFFERED=1

limit=(); suffix=""; overwrite=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --limit-per-dataset) limit=(--limit-per-dataset "${2:?--limit-per-dataset needs a number}"); shift 2 ;;
        --suffix) suffix="${2:?--suffix needs a value}"; shift 2 ;;
        --overwrite) overwrite=(--overwrite); shift ;;
        --) shift; break ;;
        -*) echo "unknown option $1" >&2; exit 2 ;;
        *) break ;;
    esac
done
[[ $# -gt 0 ]] || { echo "usage: run_real.sbatch [--limit-per-dataset N] [--suffix S] [--overwrite] config.yaml..." >&2; exit 2; }
for cfg in "$@"; do [[ -f "$cfg" ]] || { echo "no such config: $cfg" >&2; exit 2; }; done

echo "job $SLURM_JOB_ID on $(hostname) | partition $SLURM_JOB_PARTITION | $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| GPU', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
echo "commit $(git rev-parse HEAD)"

for cfg in "$@"; do
    name="$(basename "$cfg" .yaml)_real$suffix"
    echo "=== $cfg -> results/inpainting/$name | $(date)"
    "$PY" -m src.experiments.inpainting.real_pages run --config "$cfg" --device cuda --run-name "$name" \
        ${limit[@]+"${limit[@]}"} ${overwrite[@]+"${overwrite[@]}"}
    du -sh "results/inpainting/$name/outputs" || true
done
echo "finished $(date)"
