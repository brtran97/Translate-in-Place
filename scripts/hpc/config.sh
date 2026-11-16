# Explorer settings, sourced by every script in scripts/hpc/.
# Don't edit this file: copy it to scripts/hpc/config.local.sh (gitignored), keep only the
# lines you change, and edit those. Values come from "Step 0" in README.md ("Running on Explorer").

# --- Slurm (from: sacctmgr show assoc user=$USER format=account,partition,qos -P)
ACCOUNT=""                              # course account (CS 7150 allocation); empty = your default
GPU_PARTITION="gpu"                     # batch jobs: 4 h default, 8 h max, 1 GPU
SHORT_PARTITION="gpu-short"             # quick jobs: up to 2 h, higher priority
INTERACTIVE_PARTITION="gpu-interactive" # srun / Open OnDemand, up to 2 h
GPU_TYPE=""                             # optional, e.g. h200 or a100 (empty = any GPU)

# --- Software (from: module avail anaconda miniconda)
CONDA_MODULE="anaconda3"
PYTHON_VERSION="3.11"

# --- Storage: a persistent directory you own. Course storage if the class has it, otherwise
# $HOME (75 GB quota; about 16 GB is needed now). Everything lives in $STORAGE_ROOT/$USER/tip,
# so partners pointing at the same course root never collide.
STORAGE_ROOT="$HOME"

# Per-user overrides
_HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
[[ -f "$_HPC_DIR/config.local.sh" ]] && source "$_HPC_DIR/config.local.sh"

# --- Derived paths (don't override)
REPO_DIR="$(cd "$_HPC_DIR/../.." && pwd)"
if [[ "$STORAGE_ROOT" == "$HOME" ]]; then TIP_HOME="$HOME/tip"; else TIP_HOME="$STORAGE_ROOT/$USER/tip"; fi
ENV_PREFIX="$TIP_HOME/envs/tip"
DATA_DIR="$TIP_HOME/data"              # repo's data/ symlinks here (private: Manga109 license)
CKPT_DIR="$TIP_HOME/checkpoints"       # repo's checkpoints/ symlinks here
export HF_HOME="$TIP_HOME/hf_cache"    # manga-ocr + NLLB downloads (about 3 GB)
# Big, temporary outputs (synthetic data, training checkpoints). PURGED MONTHLY, not backed up:
# copy anything you need to keep back to $TIP_HOME.
SCRATCH_DIR="/scratch/$USER/tip"

activate_env() {
    module load "$CONDA_MODULE" >/dev/null 2>&1 || { echo "module load $CONDA_MODULE failed (set CONDA_MODULE in config.local.sh)"; return 1; }
    eval "$(conda shell.bash hook)"
    conda activate "$ENV_PREFIX"
}
