#!/usr/bin/env bash
# Exp. 1 stage 2, step 3 (B2): training throughput per precision x micro-batch on one GPU type, plus the
# val-pass cost. Submit one per candidate GPU, all at once (plan 2026-12-10, B2):
#     bash scripts/hpc/submit.sh --short --gpu p100 scripts/hpc/bench.sbatch
#     bash scripts/hpc/submit.sh --short --gpu v100-sxm2 scripts/hpc/bench.sbatch
#     bash scripts/hpc/submit.sh --short --big a100 scripts/hpc/bench.sbatch
#     bash scripts/hpc/submit.sh --short --big h200 scripts/hpc/bench.sbatch
# Arguments go to `python -m src.experiments.inpainting.lama_train.bench` (see its --help).
# Results: results/inpainting/stage2_bench/<gpu>/summary.json
#SBATCH --job-name=tip-bench
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/hpc/config.sh
activate_env
export PYTHONUNBUFFERED=1
echo "job $SLURM_JOB_ID on $(hostname) | partition $SLURM_JOB_PARTITION | $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "commit $(git rev-parse HEAD)"
"$PY" -m src.experiments.inpainting.lama_train.bench "$@"
echo "finished $(date)"
