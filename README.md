# Translate-in-Place

In-place manga translation with context-aware MT and manga-tuned text inpainting. CS 7150 term project.

Pipeline: **Detection → OCR → Translation → Text removal (inpainting) → Typesetting**

## Setup

```bash
git clone <repo-url> && cd Translate-in-Place
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
nbstripout --install          # strip notebook outputs on commit (once per clone)
cp .env.example .env          # fill in API keys; never commit .env
```

### Models and external code

```bash
python scripts/download_models.py --datasets
```

This fetches everything that isn't in git:

| What | Where | License |
|---|---|---|
| comic-text-detector code (cloned, not vendored) | `third_party/comic-text-detector/` | GPL-3.0 |
| `comictextdetector.pt` (manga-image-translator release beta-0.2.1) | `checkpoints/` | — |
| `big-lama.pt`, a TorchScript export of LaMa (Sanster/models) | `checkpoints/` | Apache-2.0 |
| Comic Neue Bold font | `data/fonts/` | SIL OFL 1.1 |
| OpenMantra (with `--datasets`) | `data/openmantra/` | CC BY-NC 4.0 |

The weights are checked against SHA-256 hashes. manga-ocr (`kha-white/manga-ocr-base`) and NLLB (`facebook/nllb-200-distilled-600M`) download into `~/.cache/huggingface` on first use: about 450 MB and 2.5 GB.

### Datasets (not included in this repo)

- **Manga109:** requires an academic license application. Place it under `data/manga109/` with this layout:

  ```
  data/manga109/
  ├── books.txt                  # one title per line
  ├── annotations/<title>.xml    # frames, faces, bodies, text boxes + transcriptions
  └── images/<title>/000.jpg …
  ```

  Until you have access, generate a mock dataset with the same layout and XML schema. Its images are procedural, so they contain no copyrighted content:

  ```bash
  python -m src.data.mock_manga109 --out data/manga109_mock
  python -m src.data.manga109 --root data/manga109_mock --debug   # stats + annotated pages in results/debug/
  ```

  `configs/data/manga109.yaml` points at `data/manga109`. Point `root` at the mock to work without the licensed data. Manga109 is academic-use only and may not be passed to third parties, so each collaborator downloads their own copy.
- **OpenMantra** (Hinami et al., AAAI 2021; CC BY-NC 4.0): 5 series, 214 pages, 1,592 bubbles with Japanese, English, and Chinese text, listed in reading order. Get it with `python scripts/download_models.py --datasets`, or `git clone https://github.com/mantra-inc/open-mantra-dataset.git data/openmantra`.

## Running the pipeline

```bash
python -m src.pipeline.run_pipeline --debug                     # 1 page, quick check
python -m src.pipeline.run_pipeline --run-name demo             # 3 OpenMantra + 3 Manga109 test-split pages
python -m src.pipeline.run_pipeline --images my_page.jpg        # your own pages
```

Settings live in `configs/pipeline/baseline.yaml`: models, mask mode (`pixel` or `box`), inpainter (`lama` or `telea`), and page selection. Each run writes to `results/pipeline/<run-name>/` (gitignored): a copy of the config, `summary.json` (regions and detector recall against ground-truth boxes per page), `timings.json`, and, per page, every stage's output (`00_input`, `01_detections`, `02_mask`, `03_inpainted`, `04_final`, plus `regions.json` with the OCR text and translations).

On an M-series Mac (MPS) a page takes about 4–8 s after the models load (about 10 s).

Tests: `pytest tests` runs the CPU tests in about 1 s. `RUN_SLOW=1 pytest tests` adds a run with the real models.

## Running on Explorer (Northeastern HPC)

GPU work runs on Explorer. Batch jobs (`sbatch`) handle real runs: the `gpu` partition gives one GPU for up to 8 h. A thin Open OnDemand notebook handles quick interactive checks. Both call the same `src/` code. Each person sets this up on their own account.

**0. Find your allocation** (once, on a login node: `ssh <user>@login.explorer.northeastern.edu`; SSH keys are required, see the RC "Connecting" docs):

```bash
sacctmgr show assoc user=$USER format=account,partition,qos -P   # course account and partitions
sinfo -s                                                          # partitions you can see
ls -d /courses/*7150* /projects/* 2>/dev/null                     # course or project storage
module avail anaconda miniconda 2>&1 | head -20                   # conda module name
```

`scripts/hpc/config.sh` already has the shared values: account `cs7150.202710`, module `anaconda3/2024.06`, and storage in `$HOME` (private by default, 75 GB). If yours differ, put only the changed lines in `scripts/hpc/config.local.sh` (gitignored), e.g.:

```bash
GPU_PARTITION="courses-gpu"     # if the course account is allowed on it (24 h max)
```

**1. Clone and set up** (once, on a login node). Add an SSH key on Explorer to your GitHub account so you can clone the private repo, then:

```bash
git clone git@github.com:brtran97/Translate-in-Place.git && cd Translate-in-Place
bash scripts/hpc/setup_env.sh    # conda env "tip", requirements, Jupyter kernel, models, OpenMantra
```

Data, weights, and the model cache live in `$STORAGE_ROOT/$USER/tip` (or `~/tip`), set to `chmod 700`. The repo's `data/` and `checkpoints/` are symlinks into it.

**2. Upload your own Manga109 copy** (from your laptop; the license forbids sharing it, so never put it in shared course space):

```bash
rsync -av --progress data/manga109/ <user>@xfer.discovery.neu.edu:<TIP_HOME>/data/manga109/
```

**3. Run jobs** (from the repo root on a login node):

```bash
bash scripts/hpc/submit.sh --short scripts/hpc/run_pipeline.sbatch --debug        # 1 page, gpu-short
bash scripts/hpc/submit.sh scripts/hpc/run_pipeline.sbatch --run-name demo        # 6 pages, gpu
squeue -u $USER                                                                   # job status
tail -f logs/tip-pipeline-<jobid>.out                                             # live log
```

`scripts/hpc/run_pipeline.sbatch` is the template for experiment jobs. For an interactive GPU shell, use `bash scripts/hpc/interactive.sh`.

**4. Interactive notebook:** Open OnDemand → JupyterLab → partition `gpu-interactive`, 1 GPU. Open `notebooks/01_explorer_pipeline.ipynb` with the **Python (tip)** kernel.

**5. Copy results to your laptop** (run on the laptop):

```bash
rsync -av <user>@xfer.discovery.neu.edu:<repo path>/results/pipeline/demo/ results/pipeline/demo-explorer/
```

**Storage rules:** `$HOME` has a 75 GB quota. `/scratch/$USER` is large but **purged monthly and not backed up**: use it for big temporary outputs (synthetic data, training checkpoints) and copy anything you need to keep back to `$TIP_HOME`.

## Repo structure

```
configs/       YAML configs for data generation and experiments
src/pipeline/  detection, ocr, translate, inpaint, typeset, run_pipeline.py
src/data/      Manga109 + OpenMantra loading, synthetic dataset generator (synth/)
scripts/       download_models.py; hpc/ for Explorer (setup, job template, submit helper)
src/experiments/  inpainting and translation experiments
src/eval/      image metrics, residual-text score, MT metrics
notebooks/     Open OnDemand notebooks that call into src/
results/       metric tables and figures
demo/          Gradio app
tests/         CPU tests
```

## Reproducing experiments

### Experiment 1: Text removal
TODO

### Experiment 2: Context-aware translation
TODO

## Results
TODO
