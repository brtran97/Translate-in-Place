#!/usr/bin/env bash
# Pipeline job on one GPU. Submit through submit.sh (it adds partition/account):
#     bash scripts/hpc/submit.sh --short scripts/hpc/run_pipeline.sbatch --debug
#     bash scripts/hpc/submit.sh scripts/hpc/run_pipeline.sbatch --run-name demo
# All arguments go to python -m src.pipeline.run_pipeline. Template for experiment jobs.
#SBATCH --job-name=tip-pipeline
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G                 # courses-gpu caps CPU RAM at 12 GB (submit.sh sets it per partition)
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/hpc/config.sh
activate_env
export PYTHONUNBUFFERED=1   # print progress to the log as it happens (tail -f works)

echo "job $SLURM_JOB_ID on $(hostname) | partition $SLURM_JOB_PARTITION | $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| arch', torch.cuda.get_arch_list(), '| GPU capability', torch.cuda.get_device_capability() if torch.cuda.is_available() else None)"

"$PY" -m src.pipeline.run_pipeline --device cuda "$@"
echo "finished $(date)"
