#!/usr/bin/env bash
# One-time setup on Explorer. Run on a login node from the repo root:
#     bash scripts/hpc/setup_env.sh
# Safe to re-run: existing env, symlinks, and downloads are kept.
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$REPO_DIR"

echo "== storage: $TIP_HOME"
mkdir -p "$DATA_DIR" "$CKPT_DIR" "$HF_HOME" "$SCRATCH_DIR" "$(dirname "$ENV_PREFIX")"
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
eval "$(conda shell.bash hook)"
if [[ ! -d "$ENV_PREFIX" ]]; then
    # conda-forge only: avoids the Anaconda "defaults" channel terms-of-service prompt that
    # newer conda versions show (it would hang a non-interactive setup).
    conda create -y -p "$ENV_PREFIX" -c conda-forge --override-channels "python=$PYTHON_VERSION"
fi
conda activate "$ENV_PREFIX"
pip install --upgrade pip
pip install -r requirements.txt ipykernel   # Linux torch wheels from PyPI include CUDA

echo "== Jupyter kernel 'tip' (for Open OnDemand)"
python -m ipykernel install --user --name tip --display-name "Python (tip)"

echo "== models, font, OpenMantra"
python scripts/download_models.py --datasets

echo "== check"
python - <<'PY'
import os, torch
print("torch", torch.__version__, "| CUDA build", torch.version.cuda,
      "| GPU visible:", torch.cuda.is_available(), "(False is expected on a login node)")
for p in ["data/openmantra/annotation.json", "data/fonts/ComicNeue-Bold.ttf",
          "checkpoints/comictextdetector.pt", "checkpoints/big-lama.pt",
          "third_party/comic-text-detector/inference.py", "data/manga109/books.txt"]:
    print(("ok      " if os.path.exists(p) else "MISSING ") + p)
print("HF_HOME", os.environ.get("HF_HOME"))
PY
echo
echo "Done. If data/manga109 is MISSING, upload your own copy (see README, 'Running on Explorer')."
