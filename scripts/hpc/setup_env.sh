#!/usr/bin/env bash
# One-time setup on Explorer. From the repo root:
#     bash scripts/hpc/setup_env.sh
# Started on a login node, it re-runs itself on a CPU compute node ("courses" partition):
# the cluster forbids heavy work on login nodes. Safe to re-run: existing env, symlinks,
# and downloads are kept.
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$REPO_DIR"

if on_login_node; then
    echo "== login node detected: running setup on a $CPU_PARTITION compute node (waits for a slot)"
    exec srun --partition="$CPU_PARTITION" --account="$ACCOUNT" --cpus-per-task=4 --mem=16G \
        --time=02:00:00 --pty bash "$REPO_DIR/scripts/hpc/setup_env.sh"
fi

echo "== storage: $TIP_HOME"
mkdir -p "$DATA_DIR" "$CKPT_DIR" "$HF_HOME" "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS" "$TORCH_HOME" \
    "$SCRATCH_DIR" "$(dirname "$ENV_PREFIX")"
chmod 700 "$TIP_HOME"   # Manga109 license: no access for other users

echo "== symlinks: data/ and checkpoints/ -> $TIP_HOME"
for name in data checkpoints; do
    target="$TIP_HOME/$name"
    if [[ -L "$name" ]]; then
        echo "   $name already linked -> $(readlink "$name")"
    elif [[ -e "$name" ]]; then
        echo "   $name exists as a real directory; moving its contents to $target"
        cp -rn "$name"/. "$target"/ && rm -rf "$name"
        ln -s "$target" "$name"
    else
        ln -s "$target" "$name"
    fi
done

echo "== conda env: $ENV_PREFIX (python $PYTHON_VERSION)"
module load "$CONDA_MODULE"
if [[ ! -x "$PY" ]]; then
    # conda-forge only: avoids the Anaconda "defaults" channel terms-of-service prompt.
    conda create -y -p "$ENV_PREFIX" -c conda-forge --override-channels "python=$PYTHON_VERSION"
fi
# Always the env's own python -m pip (course guide: "activate" can silently fail and pip
# then dumps gigabytes into ~/.local).
"$PY" -m pip install --upgrade pip

echo "== torch $TORCH_VERSION (cu118: kernels for P100/V100/A100/H200, runs on drivers 545 and 570)"
"$PY" -m pip install "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --index-url "$TORCH_INDEX"
# Keep the rest of requirements.txt from swapping in a newer torch built for newer GPUs
# (that imports fine, then fails with "no kernel image is available").
constraints="$TIP_HOME/cache/torch-constraints.txt"
printf 'torch==%s\ntorchvision==%s\n' "$TORCH_VERSION" "$TORCHVISION_VERSION" > "$constraints"
"$PY" -m pip install -r requirements.txt -c "$constraints" ipykernel

echo "== Jupyter kernel 'tip' (for Open OnDemand)"
"$PY" -m ipykernel install --user --name tip --display-name "Python (tip)"

echo "== models, font, OpenMantra"
"$PY" scripts/download_models.py --datasets

echo "== check"
"$PY" - <<'PY'
import os, torch
print("torch", torch.__version__, "| CUDA build", torch.version.cuda,
      "| GPU visible:", torch.cuda.is_available(), "(False is expected on a CPU node)")
# get_arch_list() is empty without a GPU; the build flags are readable on any node.
arches = torch._C._cuda_getArchFlags().split() if torch.version.cuda else []
print("compiled for:", " ".join(arches))
for need in ("sm_60", "sm_70"):
    print(("ok      " if need in arches else "MISSING ") + need + " kernels (P100 = sm_60, V100 = sm_70)")
for p in ["data/openmantra/annotation.json", "data/fonts/ComicNeue-Bold.ttf",
          "checkpoints/comictextdetector.pt", "checkpoints/big-lama.pt",
          "checkpoints/community/sanster_anime-manga-big-lama.pt",
          "data/fonts/NotoSansCJKjp-Regular.otf", "data/fonts/NotoSansCJKjp-Bold.otf",
          "data/fonts/NotoSerifCJKjp-Regular.otf", "data/fonts/NotoSerifCJKjp-Bold.otf",
          "third_party/comic-text-detector/inference.py", "data/manga109/books.txt"]:
    print(("ok      " if os.path.exists(p) else "MISSING ") + p)
print("HF_HOME", os.environ.get("HF_HOME"))
PY
echo
echo "Done. If data/manga109 is MISSING, upload your own copy (see README, 'Running on Explorer')."
