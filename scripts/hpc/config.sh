# Explorer settings, sourced by every script in scripts/hpc/.
# Defaults follow the CS 7150 course guide ("Running Notebooks on Explorer", Fall 2026).
# To change a value, put only that line in scripts/hpc/config.local.sh (gitignored).

# --- Slurm (live values, checked 2026-12-03 with scontrol/sacctmgr; they beat any doc).
# courses-gpu: 4 h default, 24 h max, 1 GPU per job, 2 GPUs / 2 jobs per user, no memory cap;
# GPUs are P100 (12 GB) and V100-SXM2 (32 GB).
# courses (CPU): 4 h default, 24 h max, 256 GB RAM cap. Env setup goes there.
ACCOUNT="cs7150.202710"                 # CS 7150 course account. Always set it: you may also have other
                                        # course accounts, and Slurm would charge the default one.
GPU_PARTITION="courses-gpu"             # batch jobs
SHORT_PARTITION="courses-gpu"           # --debug jobs (same partition, shorter time request starts sooner)
INTERACTIVE_PARTITION="courses-gpu"     # srun shell
CPU_PARTITION="courses"                 # env setup and other CPU-only work (never the login node)
GPU_TYPE=""                             # optional gres type (empty = any GPU)
# Big GPUs (A100 40 or 80 GB, H200 ~140 GB) on the general partitions, open to the course account.
# gpu: 8 h max, exactly 1 GPU per job, 4 running / 8 submitted. gpu-short: 2 h max, 2 running.
# The queue is often a day or more. Use: submit.sh --big a100|h200 (add --a100-80g for the 80 GB card).
BIG_GPU_PARTITION="gpu"
BIG_SHORT_PARTITION="gpu-short"
COURSE_GPU_MEM="12G"                    # request size, not a cap (the 6-page demo peaked at 5.5 GB)
BIG_GPU_MEM="32G"                       # general gpu partitions have no such cap

# --- Software. Drivers: course nodes 545 (CUDA <= 12.3), general gpu nodes 570 (CUDA <= 12.8).
# Pip torch bundles its own CUDA runtime, so the cuda module is optional. The P100/V100 need
# kernels for sm_60/sm_70. transformers 5 needs torch>=2.6, and the cu12x builds of those
# versions either need a newer driver or dropped sm_60/sm_70 (cu128). The cu118 builds have both.
CONDA_MODULE="anaconda3/2024.06"
CUDA_MODULE="cuda/12.1.1"
PYTHON_VERSION="3.11"
TORCH_VERSION="2.7.1"
TORCHVISION_VERSION="0.22.1"
TORCH_INDEX="https://download.pytorch.org/whl/cu118"

# --- Storage: your private course folder (only you and course staff can see it), not $HOME,
# which is capped at 75 GB. Everything lives in $STORAGE_ROOT/$USER/tip.
STORAGE_ROOT="/courses/CS7150.202710/students"

# Per-user overrides
_HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
[[ -f "$_HPC_DIR/config.local.sh" ]] && source "$_HPC_DIR/config.local.sh"

# --- Derived paths (don't override)
REPO_DIR="$(cd "$_HPC_DIR/../.." && pwd)"
if [[ "$STORAGE_ROOT" == "$HOME" ]]; then TIP_HOME="$HOME/tip"; else TIP_HOME="$STORAGE_ROOT/$USER/tip"; fi
ENV_PREFIX="$TIP_HOME/envs/tip"
PY="$ENV_PREFIX/bin/python"            # call the env's python directly (see activate_env)
DATA_DIR="$TIP_HOME/data"              # repo's data/ symlinks here (private: Manga109 license)
CKPT_DIR="$TIP_HOME/checkpoints"       # repo's checkpoints/ symlinks here
export HF_HOME="$TIP_HOME/hf_cache"    # manga-ocr + NLLB downloads (about 3 GB)
# Keep pip/conda/torch caches out of the 75 GB home quota.
export PIP_CACHE_DIR="$TIP_HOME/cache/pip"
export CONDA_PKGS_DIRS="$TIP_HOME/cache/conda_pkgs"
export TORCH_HOME="$TIP_HOME/cache/torch"
# Big, temporary outputs (synthetic data, training checkpoints). PURGED MONTHLY, not backed up:
# copy anything you need to keep back to $TIP_HOME. Never put the env here.
SCRATCH_DIR="/scratch/$USER/tip"

on_login_node() { [[ "$(hostname -s)" == explorer-* || "$(hostname -s)" == login-* ]]; }

# Loads the modules and puts the env first on PATH. Scripts still call "$PY" explicitly:
# the course guide warns that "conda activate" can silently do nothing, and pip then
# installs into ~/.local instead of the env.
activate_env() {
    module load "$CONDA_MODULE" >/dev/null 2>&1 || { echo "module load $CONDA_MODULE failed"; return 1; }
    module load "$CUDA_MODULE" >/dev/null 2>&1 || echo "warning: module load $CUDA_MODULE failed (torch bundles its own CUDA runtime)"
    [[ -x "$PY" ]] || { echo "env not found at $ENV_PREFIX: run scripts/hpc/setup_env.sh"; return 1; }
    export PATH="$ENV_PREFIX/bin:$PATH"
}
