#!/usr/bin/env bash
# Exp. 1 stage 2: one training job (C3 or C4, or a tuning run). Each job starts or resumes the run from its
# newest checkpoint, stops itself ~15 min before its time limit (checkpoint saved, exit 0), and a job that
# finds the run DONE exits at once. Chain jobs with a serial array (decision log I-4). Submit through submit.sh:
#     bash scripts/hpc/submit.sh --gpu v100-sxm2 --array 1-2%1 scripts/hpc/train.sbatch --config configs/inpainting/train_c3.yaml
#     bash scripts/hpc/submit.sh --big a100 --array 1-6%1 scripts/hpc/train.sbatch --config configs/inpainting/train_c3.yaml
#     bash scripts/hpc/submit.sh --gpu p100 --time 00:20:00 --array 1-2%1 scripts/hpc/train.sbatch \
#         --config configs/inpainting/train_c3.yaml --run-name chain_test --max-steps 100000 --stop-margin-min 15
# Arguments after the script go to `python -m src.experiments.inpainting.lama_train.train` (see its --help).
# Backup stop: Slurm sends USR1 to this script 10 min before the end (--signal=B:USR1@600). Python runs in the
# background so the trap fires at once (bash defers traps until a foreground command ends). A wait interrupted by
# the trap returns 128+signal, so we wait again while the trainer is still alive and keep its real exit status.
# A non-zero exit cancels this array's PENDING tasks: a crash in training (non-finite loss, skip guard, config
# error) would repeat in every later task from the same checkpoint. A clean stop or a DONE run exits 0.
#SBATCH --job-name=tip-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/hpc/config.sh
activate_env
export PYTHONUNBUFFERED=1

echo "job $SLURM_JOB_ID (array ${SLURM_ARRAY_JOB_ID:-none} task ${SLURM_ARRAY_TASK_ID:-none}) on $(hostname) | partition $SLURM_JOB_PARTITION | $(date)"
echo "end time ${SLURM_JOB_END_TIME:-unset} | cpus ${SLURM_CPUS_PER_TASK:-?}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| GPU', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
echo "commit $(git rev-parse HEAD)"

"$PY" -m src.experiments.inpainting.lama_train.train "$@" &
pid=$!
trap 'echo "USR1 at $(date): asking the trainer to checkpoint and stop"; kill -USR1 "$pid" 2>/dev/null || true' USR1
rc=0; wait "$pid" || rc=$?
while kill -0 "$pid" 2>/dev/null; do rc=0; wait "$pid" || rc=$?; done
if (( rc != 0 )); then
    echo "trainer exited with status $rc"
    if [[ -n "${SLURM_ARRAY_JOB_ID:-}" ]]; then
        echo "cancelling the pending tasks of array $SLURM_ARRAY_JOB_ID (the crash would repeat)"
        scancel --state=PENDING "$SLURM_ARRAY_JOB_ID" || true
    fi
fi
echo "finished $(date) (exit $rc)"
exit "$rc"
