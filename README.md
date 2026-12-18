# Translate-in-Place

Translate Japanese manga pages into English **in place**: find the text, read it, translate it, erase it from the art, and typeset the English back into the bubbles. Built as a CS 7150 Deep Learning term project (Northeastern University, Fall 2026) by brtran97 and ButterJZ.

Pipeline: **Detection → OCR → Translation → Text removal (inpainting) → Typesetting**

![One OpenMantra page through the pipeline: the original, the page with its text removed, and the English page; below, one bubble erased by zero-shot big-lama and by our fine-tuned C4 with three masks](docs/img/example_sheet.jpg)

*One page run through the pipeline (big-lama, NLLB), and one bubble close up: zero-shot big-lama against our fine-tuned C4, with a tight pixel mask, the pixel mask grown by 5 px (the default), and a box. With a tight mask or a box, big-lama redraws text-like marks; C4 mostly doesn't. Page: OpenMantra dataset (Hinami et al., AAAI 2021), rasetugari, page 003, CC BY-NC 4.0. Made with `python -m src.pipeline.example_sheet`; settings in [`docs/img/example_sheet.json`](docs/img/example_sheet.json).*

Most stages use pretrained models. The research is in two controlled experiments:

- **Text removal (Experiment 1).** We fine-tuned LaMa on synthetic manga text built from Manga109.
  - It beats zero-shot big-lama on screentone, line art and dark fill: LPIPS 0.1001 → 0.0950 on a held-out synthetic test set.
  - Training with text masks instead of random masks (C4 vs. C3) leaves far less redrawn "ghost text" when the mask is tight. On real OpenMantra pages, 0.72% vs. 2.17% of the letters survive.
  - The weights are on the Hugging Face Hub (gated, academic use): [`brtran97/translate-in-place-lama`](https://huggingface.co/brtran97/translate-in-place-lama).
  - Results below, details in [`docs/exp1_findings.md`](docs/exp1_findings.md).
- **Context-aware translation (Experiment 2).** Blind comparisons of machine translation systems on held-out manga.
  - Translating a whole page at once with Hy-MT3-7B (`--quality best`) beats translating bubble by bubble.
  - A distilled Sugoi (`--quality fast`) reaches 85% acceptable on held-out bubbles, against 79% for stock Sugoi.
  - Details in [`docs/translation_research/`](docs/translation_research/).

**Note on translation quality:** the quickstart below uses NLLB-600M (`nllb`), the one translator that runs from a fresh clone with no extra setup, and the weakest system in Experiment 2. Its English is often wrong (see the example above). `best` needs a local LLM server (see [Translation quality modes](#translation-quality-modes)); `fast` needs weights that aren't published yet ([`docs/public_release.md`](docs/public_release.md)).

## Contents

- [Quickstart: translate a page](#quickstart-translate-a-page)
- [Licenses](#licenses)
- [Citation and credits](#citation-and-credits)
- [Development setup](#development-setup)
- [Models, data and external code](#models-data-and-external-code)
- [Running the pipeline](#running-the-pipeline) and [Translation quality modes](#translation-quality-modes)
- [Running on Explorer (Northeastern HPC)](#running-on-explorer-northeastern-hpc)
- [Repo structure](#repo-structure)
- [Reproducing experiments](#reproducing-experiments) and [Results](#results)

## Quickstart: translate a page

### 1. Install

You need Python 3.12 or newer and git, plus about 9 GB of disk space (measured in a fresh clone on macOS; more on Linux, where the CUDA build of PyTorch is larger):
- 1.8 GB for the Python environment;
- 0.7 GB for the models, fonts and pages `download_models.py --datasets` fetches;
- 5.8 GB for the OCR and translation models, downloaded into `~/.cache/huggingface` on first use;
- 0.8 GB more for our C3/C4 models, if you want them (0.4 GB in `checkpoints/`, plus the same files in the Hugging Face cache).

```bash
git clone https://github.com/brtran97/Translate-in-Place.git
cd Translate-in-Place
python3 -m venv .venv
source .venv/bin/activate                      # Windows: .venv\Scripts\activate
pip install -r requirements.txt -c constraints.txt
python scripts/download_models.py --datasets   # detector, big-lama, fonts, and the OpenMantra pages (CC BY-NC 4.0)
```

`constraints.txt` pins the versions the quickstart was tested with. Pip still picks the right build for your machine, for example a CUDA build of PyTorch on Linux. The pipeline was run on macOS (Apple Silicon) and Linux (CUDA). Every pinned package also exists for Windows, but the pipeline hasn't been tested there.

### 2. Translate a page

```bash
python -m src.pipeline.run_pipeline --images data/openmantra/images/rasetugari/ja/003.jpg --run-name first_page
```

The English page is `results/pipeline/first_page/003/04_final.png`. The same folder has every stage's output:

| File | What |
|---|---|
| `00_input.png` | the page you gave |
| `01_detections.png` | detected text blocks, numbered in reading order |
| `02_mask.png` | the pixels sent to text removal |
| `03_inpainted.png` | the page with the Japanese text removed |
| `04_final.png` | the English page |
| `regions.json` | each block's box, the Japanese the OCR read and its translation |

`results/pipeline/first_page/` also holds `config.yaml` (the exact settings, with the inpainter's SHA-256), `summary.json` and `timings.json`.

To translate your own pages, pass them instead: `--images page1.png page2.jpg ...`. Pages of one chapter go in reading order. The first run downloads manga-ocr and NLLB into `~/.cache/huggingface` (5.8 GB, since transformers fetches each model in two formats), which took about a minute and a half on a fast connection. Later runs load the models in about 7 s.

### 3. Options

| Option | Effect |
|---|---|
| `--inpainter c4` | Use our fine-tuned LaMa C4 instead of big-lama (also `c3`, `telea`). |
| `--dilate 0` | Tight mask: erase only the detected text pixels (the default grows them by 5 px). Here C4 is far better than big-lama. |
| `--mask box` | Erase the whole detected text box. The default 5 px growth still applies: add `--dilate 0` for the plain box, as in the close-up above. |
| `--device cpu` | Force a device. The default picks `cuda`, then `mps`, then `cpu`. |
| `--config configs/pipeline/final.yaml --quality best` | Hy-MT3-7B translating the whole page; needs a llama.cpp server ([Translation quality modes](#translation-quality-modes)). |

C3 and C4 are gated on the Hugging Face Hub (academic, non-commercial use, because they were trained on Manga109-derived data). To use them:
1. Accept the terms once at https://huggingface.co/brtran97/translate-in-place-lama.
2. Log in on your machine with `hf auth login`.
3. Download them:

```bash
python scripts/download_models.py --finetuned                  # C3 and C4, SHA-256 checked (add "all" for the 4,000-step exports)
python -m src.pipeline.run_pipeline --images data/openmantra/images/rasetugari/ja/003.jpg --inpainter c4 --dilate 0 --run-name first_page_c4
```

With the default mask (pixel mask + 5 px), big-lama, C3 and C4 score about the same. With a tight mask or a box, C4 leaves much less text behind.

### 4. Hardware and time

Measured on OpenMantra pages (about 830×1170 px). Loading the models takes about 7 s before the first page.

| Device | Time per page | Notes |
|---|---|---|
| NVIDIA GPU (CUDA; P100) | about 2–3 s | The first page of each new page size takes 6–8 s longer while TorchScript optimizes LaMa for it. |
| Apple Silicon (MPS; M-series Mac) | about 3–5 s | The detector runs on the CPU. |
| CPU only (M-series Mac CPU) | about 11–14 s | LaMa takes 8–9 s of that; expect longer on older CPUs. |

Everything runs at the page's native resolution: downscaling destroys screentone. `--quality best` needs a GPU with about 9.5 GB free for the llama.cpp server. With it, `best`'s NLLB fallback loads on the CPU.

## Licenses

The code and documentation written for this project are licensed under **Apache-2.0** ([`LICENSE`](LICENSE)). [`NOTICE`](NOTICE) credits the code adapted from LaMa. Exceptions in this repo:

- `docs/img/` holds a page from OpenMantra after our pipeline translated it: **CC BY-NC 4.0**, credited on the image and its caption.
- The docs and tests quote short pieces of manga dialogue (OpenMantra, Manga109). They remain their rights holders' and are quoted for research purposes.

Nothing else from a dataset or a third-party model is in the repo. `scripts/download_models.py`, or the first run, fetches these under their own licenses:

| Component | License |
|---|---|
| comic-text-detector code (cloned into `third_party/` at a pinned commit) | GPL-3.0 |
| `comictextdetector.pt` (release of manga-image-translator, a GPL-3.0 project) | see manga-image-translator |
| big-lama (`big-lama.pt`; `--train`: LaMa code and `big-lama-with-discr`) | Apache-2.0 |
| ADE20k encoder for the perceptual loss (`--train` only) | BSD-3-Clause |
| community manga LaMa (Exp. 1 condition C2) | MIT |
| manga-ocr (`kha-white/manga-ocr-base`) | Apache-2.0 |
| NLLB-200 distilled 600M (`facebook/nllb-200-distilled-600M`) | CC BY-NC 4.0 |
| Comic Neue, Noto Sans/Serif CJK JP fonts | SIL OFL 1.1 |
| **Our C3/C4 weights** (`--finetuned`, gated Hub repo) | academic, non-commercial use, no redistribution (terms in the Hub repo) |
| OpenMantra (`--datasets`) | CC BY-NC 4.0 |
| Manga109 (not downloaded; apply for it yourself) | academic use only; no transfer to third parties |
| Hy-MT3-7B, Sugoi (Exp. 2 `best` / `fast`; not downloaded by this repo) | see their own terms |

comic-text-detector and manga-image-translator are GPL-3.0. They are downloaded at run time and never included here. Anyone who distributes them together with this code must follow GPL-3.0 for the combined work.

## Citation and credits

If you use this code or the C3/C4 weights, please cite the repository:

```bibtex
@misc{translateinplace2026,
  title        = {Translate-in-Place: In-place Manga Translation with Context-aware Translation and Manga-tuned Text Inpainting},
  author       = {brtran97 and ButterJZ},
  year         = {2026},
  howpublished = {\url{https://github.com/brtran97/Translate-in-Place}},
  note         = {CS 7150 Deep Learning project, Northeastern University}
}
```

Please also cite the work it builds on:
- **LaMa:** Suvorov et al., "Resolution-robust Large Mask Inpainting with Fourier Convolutions", WACV 2022.
- **Manga109:** the papers listed in its `readme.txt`, e.g. Baek et al., "Manga109-v2026"; Aizawa et al., IEEE MultiMedia 2020; Matsui et al., MTAP 2017.
- **OpenMantra:** Hinami et al., "Towards Fully Automated Manga Translation", AAAI 2021.
- **Components:** comic-text-detector, manga-ocr and NLLB-200, if you use them.

## Development setup

For working on the code (not needed to translate pages):

```bash
pip install -r requirements.txt -c constraints.txt   # includes pytest and nbstripout
nbstripout --install          # strip notebook outputs on commit (once per clone)
cp .env.example .env          # API keys for the LLM translation comparison, if you use it; never commit .env
python -m pytest tests        # CPU tests, about 3 min; RUN_SLOW=1 adds runs with the real models
```

## Models, data and external code

### Models and external code

```bash
python scripts/download_models.py --datasets
```

This fetches everything that isn't in git:

| What | Where | License |
|---|---|---|
| comic-text-detector code (cloned at a pinned commit, not vendored) | `third_party/comic-text-detector/` | GPL-3.0 |
| `comictextdetector.pt` (manga-image-translator release beta-0.2.1) | `checkpoints/` | see manga-image-translator (GPL-3.0 project) |
| `big-lama.pt`, a TorchScript export of LaMa (Sanster/models) | `checkpoints/` | Apache-2.0 |
| `sanster_anime-manga-big-lama.pt`, community manga LaMa (dreMaz/AnimeMangaInpainting, TorchScript re-host by Sanster/models); Exp. 1 condition C2, training data undocumented | `checkpoints/community/` | MIT |
| Comic Neue Bold font | `data/fonts/` | SIL OFL 1.1 |
| Noto Sans CJK JP and Noto Serif CJK JP, Regular and Bold (synthetic text) | `data/fonts/` | SIL OFL 1.1 |
| OpenMantra (with `--datasets`) | `data/openmantra/` | CC BY-NC 4.0 |

For Exp. 1 stage 2 (fine-tuning LaMa, conditions C3/C4), `--train` also fetches about 630 MB:

| What | Where | License |
|---|---|---|
| LaMa training code (`advimman/lama`, cloned at `786f5936`, not vendored) | `third_party/lama/` | Apache-2.0 |
| `big-lama-with-discr` release: generator, discriminator and perceptual-loss encoder (`best.ckpt`, 533 MB, plus `config.yaml`; from the `camenduru/big-lama` mirror, CRC32-checked against the official zip) | `checkpoints/big-lama-with-discr/` | Apache-2.0 |
| ADE20k ResNet50 encoder for the perceptual loss (`encoder_epoch_20.pth`, MIT CSAIL) | `checkpoints/lama_pl/ade20k/ade20k-resnet50dilated-ppm_deepsup/` | BSD-3-Clause (CSAILVision/semantic-segmentation-pytorch) |

```bash
python scripts/download_models.py --train
python -m src.experiments.inpainting.lama_train.check_release   # release vs. big-lama.pt, ~3 min on CPU
```

`--finetuned` fetches our fine-tuned inpainters from the gated Hub repo [`brtran97/translate-in-place-lama`](https://huggingface.co/brtran97/translate-in-place-lama) (accept its terms once, then `hf auth login`). `--finetuned all` adds the 4,000-step exports:

| What | Where | License |
|---|---|---|
| C3 and C4 exports (9,000 steps), TorchScript, with sidecar JSONs | `checkpoints/stage2/train_c{3,4}/export/` | academic, non-commercial (Hub terms) |
| with `all`: the 4,000-step exports | `checkpoints/stage2/train_c{3,4}/export_step004000/` | same |

The weights and fonts are checked against SHA-256 hashes (C3/C4 against the pins in `configs/inpainting/c{3,4}*.yaml`). manga-ocr (`kha-white/manga-ocr-base`) and NLLB (`facebook/nllb-200-distilled-600M`) download into `~/.cache/huggingface` on first use: about 0.9 GB and 4.9 GB (transformers fetches both `pytorch_model.bin` and a converted `model.safetensors`).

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

Settings live in `configs/pipeline/baseline.yaml`: models, mask mode (`pixel` or `box`), inpainter (`lama` or `telea`), and page selection. `--inpainter big-lama|c3|c4|telea`, `--mask pixel|box` and `--dilate N` override them from the command line (the presets are the Exp. 1 condition configs in `configs/inpainting/`, so the weights and SHA-256 pins match the evaluation). `--debug` and `--run-name demo` read the pages listed in the config, which include Manga109 test pages, so both need Manga109 under `data/manga109/`. Without it, pass your pages with `--images`. Each run writes to `results/pipeline/<run-name>/` (gitignored): a copy of the config, `summary.json` (regions and detector recall against ground-truth boxes per page), `timings.json`, and, per page, every stage's output (`00_input`, `01_detections`, `02_mask`, `03_inpainted`, `04_final`, plus `regions.json` with the OCR text and translations).

Times per device: [Hardware and time](#4-hardware-and-time).

### Translation quality modes

`configs/pipeline/final.yaml` has the same stages as `baseline.yaml`, plus three translation presets chosen with `--quality`. Each one translates a page's bubbles in reading order.

| Mode | Model | Acceptable (held-out, 316 bubbles) | Speed (translation step only) | Needs |
|---|---|---:|---|---|
| `fast` | Distilled Sugoi, 276M, CTranslate2 | 85% | about 50 ms per bubble on CPU, under 1 s per page | `models/sugoi_ft/noctx/` (local; see below) |
| `best` | Hy-MT3-7B Q4_K_M, translating the whole page in one request with the end of the previous page as context | 88% for the per-bubble version; whole-page translation beats that on 49 of 68 decided held-out pages | about 1.1 s per page (at most 2.9 s) on an RTX 4080 Laptop; needs about 9.5 GB of GPU memory | a running llama.cpp server |
| `nllb` (default) | NLLB-200 600M, the proposal's baseline | — | about 380 ms per bubble on CPU | Hugging Face download |

- The acceptable rates are blind grades on human-transcribed Japanese, with no OCR errors. Stock Sugoi scores 79%.
- `fast` (laptop CPU) and `best` (laptop GPU) were timed on all 84 held-out pages (626 bubbles). `nllb` was timed on three of those pages, on the CPU. In the `best` run, 2 of the 626 bubbles fell back to `fast`.
- `best` reads a page as one scene: split sentences connect, and names and pronouns stay consistent. In a blind page-level comparison on held-out it beat the per-bubble context prompt 49 / 19 pages. The same prompt filled with random bubbles did not beat it, so the gain comes from the page content (`docs/translation_research/context_formats_findings.md`).
- `fast` is better and faster than `nllb`. `nllb` is the default only because it is the one mode that runs from a fresh clone: `fast` needs the distilled Sugoi weights, which aren't published (`docs/public_release.md`). Exp. 2's own runs used `fast`.

```bash
python -m src.pipeline.run_pipeline --config configs/pipeline/final.yaml --quality nllb --images my_page.jpg

# best: start Hy-MT3 first (llama.cpp's llama-server), then
llama-server -m models/gguf/hy-mt3/Hy-MT3-7B-Q4_K_M.gguf --port 8091 -ngl 99 -np 8 -c 16384
python -m src.pipeline.run_pipeline --config configs/pipeline/final.yaml --quality best --images my_page.jpg
```

In `best`, a page line that is missing or not English is translated again on its own with the per-bubble context prompt, then with the plain prompt, and then falls back to `nllb` (`fast` in Exp. 2's runs; the public default is `nllb` because the fallback is loaded with `best`). Pass the pages of one chapter in reading order: the last bubbles of each page, with their English, become context for the next page. `format: bubble` in `final.yaml` restores the per-bubble prompt.

The distilled Sugoi weights are not committed. Rebuild them with `scripts/translation/distill_teacher.py` and then `scripts/translation/train_sugoi.py` (see `docs/translation_research/findings.md`).

The `fast` translator needs `ctranslate2` and MIT's manga-image-translator (`third_party/`). Neither is in `requirements.txt`, on purpose (decision log I-6): `pip install ctranslate2` alone doesn't make `fast` run. `nllb` needs nothing extra, and `best` needs only the running llama.cpp server (its fallback is `nllb`; with `fallback: fast` it would need what `fast` needs). Context only reaches across bubbles on the same page. CTranslate2's wheels need CUDA 12's cuBLAS. If that library is missing (for example, a torch build that ships only CUDA 13), `fast` warns and runs on the CPU, which is fast enough at under 1 s per page.

Tests: `pytest tests/test_translate.py` runs the translator tests in a few seconds (the distilled Sugoi test skips without its model). `RUN_SLOW=1` adds a run with the real models.

## Running on Explorer (Northeastern HPC)

GPU work runs on Explorer, set up to follow the CS 7150 course guide ("Running Notebooks on Explorer"). Batch jobs (`sbatch`) handle real runs; a thin Open OnDemand notebook handles quick interactive checks. Both call the same `src/` code. Each person sets this up on their own account.

**Bigger GPUs:** the general `gpu` / `gpu-short` partitions (A100 40 or 80 GB, H200 ~140 GB; 8 h / 2 h max; exactly 1 GPU per job; 4 running / 8 submitted jobs on `gpu`) also accept our account, but their queue was about 1.5 days on 2026-11-15. Add `--big a100` or `--big h200` to `submit.sh` for jobs that need them (e.g. LaMa fine-tuning), and check the wait first with `--test-only`. `--big a100` can land on either A100 size; add `--a100-80g` to force the 80 GB card (only one node has it).

**What the course gives us:** account `cs7150.202710`, partition `courses-gpu` (P100 12 GB or V100 32 GB, 1 GPU per job, 2 jobs at a time, 4 h default / 24 h max), `courses` for CPU-only work (24 h max), and a private folder `/courses/CS7150.202710/students/<user>` (only you and course staff can see it). `scripts/hpc/config.sh` already has these values; put any personal overrides in `scripts/hpc/config.local.sh` (gitignored).

**Rules from the guide that the scripts follow:**
- **Never compute on a login node** (a bot reports it). `setup_env.sh` moves itself onto a `courses` node; jobs go through `sbatch`/`srun`.
- **torch is pinned to the cu118 build** (`torch==2.7.1`, `torchvision==0.22.1`). The guide suggests cu121 (`torch 2.5.1`), but transformers 5 needs `torch>=2.6`. The course nodes' driver (545) supports CUDA <= 12.3 (the general `gpu` nodes run 570, CUDA <= 12.8), and the cu128 wheels lack P100/V100 kernels ("no kernel image is available"), so cu118 is the build that fits. `setup_env.sh` installs it, pins it while installing the rest, and checks for `sm_60`/`sm_70`.
- **Envs and caches live in your course folder**, not `$HOME` (75 GB, a full home kills OOD sessions) and not `/scratch` (purged monthly).
- **Never `conda init`, never `module load` in `.bashrc`, and don't `module purge`** (it drops the compute nodes' internet proxy; fix with `module load explorer`). The scripts load modules themselves.
- **pip runs as `<env>/bin/python -m pip`**, so nothing lands in `~/.local`.
- **Free the GPU when done**: idle GPU jobs are cancelled after 1 h, and the pool is shared with the class.

**1. Clone and set up** (once). Log in (`ssh <user>@login.explorer.northeastern.edu`, SSH keys required), add an SSH key made on Explorer to your GitHub account, then:

```bash
cd /courses/CS7150.202710/students/$USER
git clone git@github.com:brtran97/Translate-in-Place.git && cd Translate-in-Place
bash scripts/hpc/setup_env.sh    # runs on a courses node: conda env, cu118 torch, requirements, kernel, models, OpenMantra
ln -s "$PWD" ~/Translate-in-Place                               # OnDemand's file browser starts in ~
```

Data, weights, env, and caches live in `/courses/CS7150.202710/students/$USER/tip` (`chmod 700`). The repo's `data/` and `checkpoints/` are symlinks into it.

**2. Upload your own Manga109 copy** (from your laptop; the license forbids sharing it, so never put it in shared course space):

```bash
rsync -av --progress data/manga109/ <user>@xfer.discovery.neu.edu:/courses/CS7150.202710/students/<user>/tip/data/manga109/
```

**3. Run jobs** (from the repo root on a login node; submitting is fine there):

```bash
bash scripts/hpc/submit.sh --short scripts/hpc/run_pipeline.sbatch --debug        # 1 page, 1 h limit
bash scripts/hpc/submit.sh scripts/hpc/run_pipeline.sbatch --run-name demo        # 6 pages
bash scripts/hpc/submit.sh --test-only --big a100 scripts/hpc/run_pipeline.sbatch  # estimated start on an A100, nothing runs
bash scripts/hpc/submit.sh --mem 32G --time 08:00:00 --array 1-3%1 <job.sbatch>     # memory, time limit, serial array
squeue -u $USER                                                                   # job status
tail -f logs/tip-pipeline-<jobid>.out                                             # live log
seff <jobid>                                                                      # CPU/memory actually used
gpu-logs <jobid>                                                                  # GPU utilization per 5 min (from a compute node)
```

`scripts/hpc/run_pipeline.sbatch` is the template for experiment jobs. For an interactive GPU shell, use `bash scripts/hpc/interactive.sh`.

**4. Interactive notebook:** OnDemand → My Interactive Sessions → **JupyterLab (Python)** under Courses. Tick "Local Anaconda install", path `/courses/CS7150.202710/shared/env/cs7150/bin` (the shared course env runs JupyterLab), working directory `/courses/CS7150.202710/students/<user>`, partition `courses-gpu`, CUDA module `cuda/12.1.1`, 1–2 h, 4 CPUs, 12 GB. The Explorer clone is for running, not committing (commit from your laptop), so it has no nbstripout filter: before `git pull` there, run `git checkout -- notebooks/` to drop the outputs JupyterLab saved. In the file browser, open `Translate-in-Place/notebooks/01_explorer_pipeline.ipynb` (through the `~/Translate-in-Place` link from step 1) and pick the **Python (tip)** kernel (our env, registered by `setup_env.sh`). Delete the session when done.

**5. Copy results to your laptop** (run on the laptop):

```bash
rsync -av <user>@xfer.discovery.neu.edu:/courses/CS7150.202710/students/<user>/Translate-in-Place/results/pipeline/demo/ results/pipeline/demo-explorer/
```

**Storage rules:**
- `/scratch/$USER` is large but **purged monthly and not backed up**: use it only for big temporary outputs (synthetic data) and copy anything you need to keep back to your course folder. Write training checkpoints to the course folder, not scratch, or a purge can take the restart state with it.
- The course space is **1 TB shared by the whole class**, and **student folders are deleted when the course ends**. Copy final checkpoints and results off Explorer before then (checkpoints go to the Hugging Face Hub).
- Copies *within* the cluster (scratch ↔ course folder) run on a compute node (`srun -p courses --account=cs7150.202710 --pty bash`), not the login node. `check-quota <path>` (also from a compute node) shows usage.

**Long jobs:** `courses-gpu` stops jobs at 24 h and `gpu` at 8 h. Longer training must checkpoint and resume, run as a serial job array (`submit.sh --array 1-N%1`, one task at a time, each loading the latest checkpoint; `scripts/hpc/train.sbatch` does this for stage 2). `submit.sh` passes `--mem` only when you give it (otherwise the job script's `#SBATCH --mem` applies), and with `--big` it defaults to `--time 08:00:00`. Routine maintenance is the **first Tuesday of every month**; Slurm won't start a job that can't finish before it.

## Repo structure

```
LICENSE, NOTICE  Apache-2.0; NOTICE credits the LaMa code we adapted and lists what the license doesn't cover
constraints.txt  tested versions for pip install -r requirements.txt -c constraints.txt
configs/       YAML configs for data generation and experiments
src/pipeline/  detection, ocr, translate, inpaint, typeset, run_pipeline.py, example_sheet.py (the README image)
src/data/      Manga109 + OpenMantra loading, synthetic dataset generator (synth/)
scripts/       download_models.py; hpc/ for Explorer (setup, job template, submit helper)
src/experiments/  inpainting and translation experiments
src/eval/      image metrics, residual-text score, MT metrics
notebooks/     Open OnDemand notebooks that call into src/
results/       metric tables and figures
tests/         CPU tests
docs/          architecture.md (code layout, data, models, setup in detail), decision_log.md, exp1_findings.md,
               public_release.md (release choices), translation_research/ (Exp. 2); img/ (README image, CC BY-NC 4.0)
```

## Reproducing experiments

### Experiment 1: Text removal

#### Synthetic test set

Built from Manga109 test titles (split by title), so every sample has an exact clean target. Everything comes from a config and a seed:

```bash
python -m src.data.synth.generate --config configs/data/synth_test.yaml            # every usable window -> data/synth/test
python -m src.data.synth.generate --config configs/data/synth_test.yaml --debug    # 5 per type, CPU, + contact sheet
```

- Native 512x512 crops clear of annotated text and COO sound effects, never across the spine, at most 2 per page. Four background types: white bubble, screentone, line art, dark fill.
- Every usable window is taken, up to 150 per type. The 11 test titles have only 391 pages with a usable window (most fit one), so expect about 60-75 per type; the counts made and the shortfall against 150 are in `config.yaml`. A census of each title sets per-title quotas, with the types sharing each title's pages evenly. Filters are never relaxed to fill a type.
- Rejected crops: comic-text-detector finds a box or 300+ px of raw text mask (titles, handwriting, SFX), under 3% ink, or colour.
- One Japanese text block per sample (Manga109 transcriptions of the same split, Noto CJK JP fonts), mostly vertical, laid out character by character. White-bubble samples get a drawn bubble (part of the target); art samples go where the background classifier (`src/data/background.py`) gives the wanted type, at most 85% near-white, not across a panel border.
- Degradation touches the text only: the text layer is blurred and the input gets one JPEG pass, then the original is pasted back in every 8x8 block the text doesn't touch and outside the scored region. The target is the untouched scan, and the input equals it outside the scored region (`run_eval` checks this exactly).
- The output root holds `config.yaml` (as run, with font hashes and the git commit), `census.json` and `manifest.csv`. Generated samples are Manga109 pixels: never commit them.
- The background classifier was checked against 100 hand-labeled train regions: `python -m src.data.background_check make`, label the CSV, then `... score <csv> [--recompute]` (66/74 agree).
- **Caveat for per-type results:** screentone, line art and dark fill are labels from that rule-based classifier, not ground truth. Borderline regions (dense hatching, dark textured tone) can land in either neighbouring type. White bubbles are exact, since the bubble is drawn.

#### Train and val splits, training masks (stage 2)

The fine-tuned conditions C3 and C4 train on synthetic samples from the 87 train titles and watch their training on the 11 val titles. Both splits use the generator and filters of the test split:

```bash
python -m src.data.synth.generate --config configs/data/synth_val.yaml      # like test -> data/synth/val
python -m src.data.synth.generate --config configs/data/synth_train.yaml    # every usable window x 3 -> data/synth/train
python -m src.data.synth.generate --config configs/data/synth_train.yaml --debug --books ARMS Akuhamu AosugiruHaru
python -m src.experiments.inpainting.lama_train.mask_stats --root data/synth/train --epochs 2
```

- **Train:** every usable 512 window, each with **3 text renderings** (`variants_per_window: 3`; ids `<window>v0..v2`, `variant` in `meta.json` and `manifest.csv`). Quotas, `made_windows` and the shortfall count windows; `made` counts samples. With one variant (test, val), the generator writes neither key, so the test split regenerates byte for byte. As generated (seed 0): train 2,493 windows → 7,404 samples (about 37 min on a laptop CPU, 4.0 GB); val 352 samples.
- **Val:** built exactly like the test split. It's for training curves and tuning only, never reported.
- **Training masks** (`src/experiments/inpainting/lama_train/masks.py`): C4 trains on the text's pixel mask dilated by a random 0–8 px. C3 trains on LaMa-style random strokes or boxes grown to the same area (within ±10%, paired per sample and epoch), placed anywhere on the crop, or inside the bubble interior eroded by 2 px for white-bubble samples. Every mask is seeded by (seed, epoch, sample), so C3 and C4 see the same crops in the same order and a resumed run sees the same masks. `mask_stats` checks the area match per background type (`results/inpainting/stage2_masks/summary.json`: every uncapped C3 mask within ±10% on the train split) and writes a contact sheet to the gitignored `results/debug/stage2_masks/`.

#### Fine-tuning C3 and C4 (stage 2)

`src/experiments/inpainting/lama_train/train.py` fine-tunes big-lama from the `big-lama-with-discr` release (`download_models.py --train`) as C3 or C4. `configs/inpainting/train_c3.yaml` and `train_c4.yaml` differ only in `condition` and `run_name`; tuning runs change settings with CLI overrides (`--help`), never by editing them. The committed values are the final ones (PR #26, option C; decision log E1-40 to E1-46): fp32, micro-batch 2 × 4 (effective batch 8), G BatchNorm frozen, D BatchNorm in train mode, learning rates 3e-5 / 3e-6 (G / D), `gp_coef` 0.001 and 9,000 steps (~9.7 epochs), all on a P100. The settings were chosen on two 2,000-step C3 pilots and reused for C4.

```bash
python -m src.experiments.inpainting.lama_train.train --debug        # tiny G/D on the *_debug splits, CPU, ~20 s
python -m src.experiments.inpainting.lama_train.bench --debug        # the throughput bench, tiny, CPU
# on Explorer (after copying data/synth/{train,val} to $TIP_HOME/data/synth/):
bash scripts/hpc/gpu_wait.sh                                         # queue + estimated start per candidate GPU (read-only)
bash scripts/hpc/submit.sh --short --gpu p100 --time 01:30:00 scripts/hpc/bench.sbatch --modes fp32
# a C3 pilot at one learning rate (results/inpainting/stage2_tune/), as run for the LR choice
bash scripts/hpc/submit.sh --gpu p100 --time 03:30:00 --array 1-2%1 scripts/hpc/train.sbatch --config configs/inpainting/train_c3.yaml \
    --run-name c3_pilot_lr3e-5 --lr-g 3e-5 --lr-d 3e-6 --max-steps 2000 --val-every 500 \
    --out-root results/inpainting/stage2_tune --ckpt-root checkpoints/stage2_tune
# the final runs (same for train_c4.yaml); ~10 h per run on a P100, so --time covers it with margin
bash scripts/hpc/submit.sh --gpu p100 --time 12:00:00 --array 1-2%1 scripts/hpc/train.sbatch --config configs/inpainting/train_c3.yaml
```

- **One run = one folder pair:** results in `results/inpainting/stage2/<run>/` (`config.yaml`, `metrics.csv`, `val.csv`, `val/step_NNNNNNN/`, `run_log.jsonl`, `export.json`), checkpoints in `checkpoints/stage2/<run>/` (last 2 + `final_<step>.pt`, `DONE`, `export/<run>.pt`).
- **Resume:** a job starts or resumes the run from its newest checkpoint, stops itself 15 min before its time limit (or on Slurm's USR1) after saving, and exits 0, so a serial array (`--array 1-N%1`) continues it. Resume is exact up to GPU nondeterminism (data order, masks, optimizer and RNG states are restored) and refuses a checkpoint whose training settings differ; operational settings (`max_steps`, `val_every`, ...) may change, and raising `max_steps` continues a finished run.
- **Validation** scores the val split exactly like `run_eval` on the test split (step 0 = C1, checked to the last digit), so `compare.py` can bootstrap any two checks: `python -m src.experiments.inpainting.compare --runs <run>/val/step_0000000 <run>/val/step_0002000 --out ...`.
- **Export:** the run that reaches `max_steps` writes a TorchScript file with big-lama.pt's `forward(img, mask)`, so `LamaInpainter` evaluates it like C1. Step 5 uses each run's fixed-budget `final`, never the best checkpoint on val (commands in "Evaluating C3 and C4" below). Paths in the run's records (`export.json`, val configs, run log) stay relative to the repo, also through the `checkpoints/` and `data/` symlinks on Explorer.

#### Background count of real text

How much real text sits on each background type: every annotated text box of the Manga109 test split and every OpenMantra bubble, labeled by the same classifier with the text pixels masked out (detector text mask dilated 3 px). Then a 100-region hand-check corrects the shares.

```bash
python -m src.experiments.inpainting.background_count run          # ~12 min CPU; detector output cached in data/cache/
python -m src.experiments.inpainting.background_count run --debug  # 5 pages per dataset + overlays in results/debug/
python -m src.data.background_check make --from-count results/inpainting/background_count --out results/debug/background_count_check
python -m src.experiments.inpainting.background_count correct --run results/inpainting/background_count \
    --labels results/debug/background_count_check/labels.csv
```

The run folder holds `config.yaml`, `per_region.csv` (ids, labels and features, no coordinates), `summary.json`, `corrected.json` and `hand_labels.csv`. The full commands, including the sensitivity runs and the pages excluded from the hand-check, are in `docs/exp1_findings.md`.

#### Conditions

Each condition is one config, scored by the same runner on synthetic samples (`input`, `target`, `mask_pixel`, `mask_box`, `meta.json`; format in `src/data/synth/io.py`):

| Condition | Config | Model |
|---|---|---|
| C0 | `configs/inpainting/telea.yaml` | OpenCV Telea, radius 3 |
| C1 | `configs/inpainting/big_lama.yaml` | big-lama, zero-shot |
| C2 | `configs/inpainting/community_lama.yaml` | community manga LaMa, zero-shot |
| C3 | `configs/inpainting/c3.yaml` | big-lama fine-tuned on our train crops with random masks (stage 2; see "Evaluating C3 and C4") |
| C4 | `configs/inpainting/c4.yaml` | big-lama fine-tuned on our train crops with text masks (stage 2) |
| reference | `configs/inpainting/white_fill.yaml` | paint the hole white (synthetic only; not a hypothesis condition, it shows what pixel metrics reward on textures) |

```bash
python -m src.experiments.inpainting.run_eval --config configs/inpainting/community_lama.yaml
python -m src.experiments.inpainting.run_eval --config configs/inpainting/community_lama.yaml --debug   # 3 samples, CPU
```

- The test samples are the synthetic test set above, in `data/synth/test`. `--data-root` points the runner at another sample folder, and `--device` overrides the config.
- Results go to `results/inpainting/<run_name>/`: `config.yaml`, `per_sample.csv`, `summary.json` (written last), and inpainted PNGs under `outputs/` (gitignored). An existing run is only replaced with `--overwrite`.
- Every condition runs with three inference masks (pixel, pixel dilated 5 px, box), scored inside a fixed region per sample. LaMa configs pin the checkpoint's SHA-256 and refuse a different file.
- **C2 caveat:** the community model's training data is undocumented and may include Manga109 or OpenMantra. The caveat is stored in each C2 run's `summary.json` and has to accompany C2 numbers wherever they're reported.

#### Running all conditions on Explorer and comparing them

All conditions go in one Slurm job, so they run on the same GPU. Every Exp. 1 evaluation runs on a **P100** (`--gpu p100`), so stage 2 evaluations can be compared with stage 1 (`compare` refuses mixed GPUs). The test split has to be copied to `$TIP_HOME/data/synth/test/` first (it's gitignored).

```bash
# on Explorer, from the repo: a 3-sample CUDA smoke test, then the full runs
bash scripts/hpc/submit.sh --short --gpu p100 scripts/hpc/run_eval.sbatch --limit 3 --suffix _cuda_smoke configs/inpainting/{white_fill,telea,big_lama,community_lama}.yaml
bash scripts/hpc/submit.sh --gpu p100 scripts/hpc/run_eval.sbatch configs/inpainting/{white_fill,telea,big_lama,community_lama}.yaml

# paired bootstrap over the finished runs (CPU, seconds)
python -m src.experiments.inpainting.compare \
    --runs results/inpainting/{white_fill,telea,big_lama,community_lama} --out results/inpainting/stage1_synth
```

- `compare` resamples **Manga109 pages** within each background type (10,000 replicates, 95% percentile intervals). A page's crops are drawn together, and every condition and inference mask uses the same draws, so differences are paired. Group PSNR comes from the group's mean MSE in every replicate.
- It writes `table.csv` (estimate and interval per run × inference mask × background × metric), `comparisons.csv` (paired differences between runs at each mask, and between masks within each run), and `summary.json` (input runs with checkpoint SHA-256, device and GPU, and median interval widths per background).
- It refuses runs that aren't paired: different samples, evaluation regions, holes or inference masks, a missing row, an incomplete run (no `summary.json`), or a different device or GPU. It also refuses rows without a Manga109 book and page, so it never quietly resamples single crops instead of pages. Every check runs before an earlier result in `--out` is cleared.
- Caveats for the report: crops from one title are still correlated (11 test titles, too few to resample), and no multiple-comparison correction is applied.

#### Real pages: residual-text score

Real pages have no clean ground truth, so they're scored by what text remains. For each comic-text-detector block on the input page, the detector runs again on the inpainted page. If it finds text there (an output block, or ≥ 20 raw text-mask pixels), manga-ocr reads the block's crop. Letters and digits are counted, capped at the block's own input count. The residual ratio is Σ letters out / Σ letters in. The page set is frozen in `configs/data/real_pages.csv`: all 214 OpenMantra pages plus 10 seeded pages per Manga109 test title.

```bash
# on Explorer: C0–C2 in one P100 job (~1.5 h; inpainted PNGs stay in each run's outputs/ on Explorer)
bash scripts/hpc/submit.sh --gpu p100 scripts/hpc/run_real.sbatch configs/inpainting/{telea,big_lama,community_lama}.yaml

# on the laptop, after copying each run folder (without outputs/): paired page bootstrap per dataset
python -m src.experiments.inpainting.real_pages compare \
    --runs results/inpainting/{telea,big_lama,community_lama}_real --out results/inpainting/stage1_real

# blind hand-check: contact sheets + labels.csv in results/debug/real_pages_check/, then score the labels
python -m src.experiments.inpainting.real_pages check make --runs results/inpainting/{telea,big_lama,community_lama}_real
python -m src.experiments.inpainting.real_pages check score

python -m src.experiments.inpainting.real_pages run --config configs/inpainting/telea.yaml --debug   # 5 pages, CPU
```

- Each run writes `config.yaml`, `per_page.csv`, `per_region.csv` (counts only: no coordinates, no OCR text) and `summary.json` to `results/inpainting/<config stem>_real/`.
- `compare` refuses runs that are incomplete or made on a different page list, GPU, detector, OCR model or gate setting.
- Settings (gate, OCR, sound-effect cutoff) are in `configs/data/real_pages.yaml`. They were fixed on Manga109 train pages before the frozen pages were run.

#### Qualitative grids

`qual_grid` draws saved outputs side by side without rerunning anything. Each row is one sample and inference mask: input (hole outlined in red) | target | each run's output, with that sample's scores from `per_sample.csv` under each tile. By default every tile shows a square around the text, so marks and halos stay visible.

```bash
# C2 marks in empty bubbles: the 12 white bubbles where C2 trails C1 most on LPIPS (box mask)
python -m src.experiments.inpainting.qual_grid --name c2_bubble_marks --background white_bubble \
    --masks box --sort community_lama:box:lpips-big_lama:box:lpips --top 12
# dark fill: C1 better on SSIM, C2 better on PSNR, largest PSNR gaps first
python -m src.experiments.inpainting.qual_grid --name dark_fill_ssim_psnr --background dark_fill --masks box \
    --metrics ssim,psnr --where 'community_lama:box:ssim-big_lama:box:ssim<0' \
    --sort community_lama:box:psnr-big_lama:box:psnr --order best --top 6
python -m src.experiments.inpainting.qual_grid --per-background 2 --masks pixel_dil5 --name per_background
python -m src.experiments.inpainting.qual_grid --help    # all selection options; --debug for 3 samples
```

- **Keys:** `RUN:MASK:METRIC` names one score, and `KEY-KEY` names a paired gap.
  - `--where` filters on keys.
  - `--sort` with `--order worst|best` orders the samples. For LPIPS, MAE and MSE, worst means higher; for PSNR and SSIM, it means lower.
  - One count option picks how many: `--top N`, `--random N` or `--per-background N`.
- **Output:** `results/debug/qual_grid/<name>.png`, plus a `.json` sidecar. The sidecar holds the command, the commit, the runs and their SHA-256, every shown score, the selection rule and the Manga109 titles shown.
- **License:** the crops come from Manga109, so the script refuses any output path that git would track. Figures stay local. A figure used in the report credits each title's author ("courtesy of [Author]"; the sidecar lists the titles) and cites Manga109. Its caption states the selection rule, e.g. "the 12 bubbles where C2 trails C1 most", so selected cases aren't read as typical ones.

#### Real-page figure (C1 | C3 | C4 on the same real regions)

`real_grid` shows real OpenMantra regions after each real-page run, with "letters left / letters in" from `per_region.csv` under each tile and no OCR text. Rows follow a fixed rule (decision log E1-50): per inference mask, the 2 regions with the largest positive C3 − C4 gap in letters left, then 1 seed-0 random region with text, at most one region per page. The input tile outlines the hole in red (rebuilt from the run's region boxes and, for pixel masks, the detector's cached text mask; it must match `hole_px` in `per_page.csv` and `per_region.csv`) and the scored region in blue; rows are labelled tight mask / dilated N px / box mask. The output pages and the detector cache live on Explorer, so `select` (CSVs only) writes the list of files `build` needs:

```bash
python -m src.experiments.inpainting.real_grid select --name f3_real_pages     # rows + results/debug/real_grid/f3_real_pages.needed.txt
rsync -rtk --files-from=results/debug/real_grid/f3_real_pages.needed.txt \
    <user>@xfer.discovery.neu.edu:/courses/CS7150.202710/students/<user>/Translate-in-Place/ ./   # read-only, ~24 files
python -m src.experiments.inpainting.real_grid build --name f3_real_pages      # results/debug/real_grid/f3_real_pages.png + .json
python -m src.experiments.inpainting.real_grid select --help                   # --gap, --masks, --top, --random, --debug
```

`select` refuses runs that weren't made on the frozen page list (except with `--debug`); `build` refuses if the runs or their counts changed since `select`, if a needed file is missing, if the runs' region boxes disagree (any region of the page), or if the rebuilt hole doesn't match `hole_px`. Use `rsync -rtk`, not `-a`: `-k` follows Explorer's `data/` symlink (the detector cache sits under it), and leaving out `-a`'s permissions keeps Explorer's setgid bit off your local folders. Dry-run first with `-n`. Like `qual_grid`, it only writes to gitignored paths. A figure used in the report credits OpenMantra (Hinami et al., AAAI 2021; CC BY-NC 4.0, noting the pages are cropped and inpainted).

#### Evaluating C3 and C4 (stage 2, step 5)

C3 and C4 are scored exactly like C1: `configs/inpainting/c3.yaml` and `c4.yaml` equal `big_lama.yaml` except for `run_name`, the weights (each training run's final TorchScript export, `checkpoints/stage2/train_c{3,4}/export/train_c{3,4}.pt`) and the SHA-256 pin (`tests/test_stage2_eval.py` checks this). Both run on a P100 and are compared with stage 1's C1 runs (`big_lama`, `big_lama_real`), which aren't rerun.

The pins hold each final (9,000-step) export's SHA-256 from `results/inpainting/stage2/train_c{3,4}/export.json` (PR #27); `tests/test_stage2_eval.py` checks them against `export.json`, and the loader refuses a file that doesn't match. A new training run needs new pins (a placeholder such as `"PENDING_export_json"` is refused at load). The 4,000-step intermediate exports (E1-39) are evaluated the same way with `configs/inpainting/c{3,4}_step4000.yaml` (run names `c{3,4}_step4000`, compare outputs `stage2_{synth,real}_step4000`).

```bash
# the pins (laptop, after the training results are pulled)
for r in c3 c4; do python -c "import json,sys; print(sys.argv[1], json.load(open(f'results/inpainting/stage2/train_{sys.argv[1]}/export.json'))['sha256'])" $r; done

# on Explorer, after git pull: exports present and equal to the pins, input detection/OCR cache still there
ls checkpoints/stage2/train_c3/DONE checkpoints/stage2/train_c4/DONE
sha256sum checkpoints/stage2/train_c3/export/train_c3.pt checkpoints/stage2/train_c4/export/train_c4.pt
ls data/cache/real_pages | head

# CUDA smoke tests (pred_outside_maxdiff must be 0), then the full runs, all on a P100
bash scripts/hpc/submit.sh --short --gpu p100 scripts/hpc/run_eval.sbatch --limit 3 --suffix _cuda_smoke configs/inpainting/{c3,c4}.yaml
bash scripts/hpc/submit.sh --short --gpu p100 scripts/hpc/run_real.sbatch --limit-per-dataset 2 --suffix _cuda_smoke configs/inpainting/{c3,c4}.yaml
bash scripts/hpc/submit.sh --gpu p100 scripts/hpc/run_eval.sbatch configs/inpainting/{c3,c4}.yaml
bash scripts/hpc/submit.sh --gpu p100 --time 03:00:00 scripts/hpc/run_real.sbatch configs/inpainting/{c3,c4}.yaml

# on the laptop: copy the runs back (synthetic outputs/ for qual_grid; real-page outputs/ stay on Explorer)
R=<user>@xfer.discovery.neu.edu:/courses/CS7150.202710/students/<user>/Translate-in-Place/results/inpainting
for r in c3 c4; do
  mkdir -p results/inpainting/$r results/inpainting/${r}_real
  rsync -av $R/$r/ results/inpainting/$r/
  rsync -av --exclude outputs/ $R/${r}_real/ results/inpainting/${r}_real/
done

# paired page bootstraps (CPU, seconds); run order C1, C3, C4 gives C3-C1, C4-C1 and C4-C3
python -m src.experiments.inpainting.compare --runs results/inpainting/{big_lama,c3,c4} --out results/inpainting/stage2_synth
python -m src.experiments.inpainting.real_pages compare --runs results/inpainting/{big_lama,c3,c4}_real --out results/inpainting/stage2_real

# secondary, added after the main results (decision log E1-53): C3 and C4 against the community model C2
python -m src.experiments.inpainting.compare --runs results/inpainting/{community_lama,c3,c4} --out results/inpainting/stage2_synth_vs_c2
python -m src.experiments.inpainting.real_pages compare --runs results/inpainting/{community_lama,c3,c4}_real --out results/inpainting/stage2_real_vs_c2
```

Where each hypothesis is read (rows with `kind=run`):

| Hypothesis | File | Rows | Headline |
|---|---|---|---|
| H1: fine-tuning beats zero-shot big-lama | `stage2_synth/comparisons.csv` | `a=big_lama`, `b=c3` (C4−C1 alongside) | `metric=lpips`, `inference_mask=pixel_dil5`, `background=all`, then per background |
| H2: text masks beat random masks | `stage2_synth/comparisons.csv` | `a=c3`, `b=c4` | the same |
| H3: the H2 gain holds on real pages | `stage2_real/comparisons.csv` | `a=c3_real`, `b=c4_real`, per `dataset` | `metric=residual_ratio`, `background=all`, at `inference_mask` `pixel` and `box` (E1-37) |

- The H1/H2 headline was fixed before any C3/C4 result existed. The other metrics and masks are reported as secondary results.
- Per-background rows sit next to `all`: the synthetic split is 69% art backgrounds, while about 97% of real text is on white, so the synthetic `all` doesn't stand for real pages.
- For H3, `pixel_dil5` is reported but not tested: C1 already leaves under 1% of letters there. A low `box` score only rules out text-like marks (Telea scores low with blurry smears), so box results need the figures.
- `compare` refuses runs made on another GPU model. Stage 1's C1 ran on a Tesla P100-PCIE-12GB. If it ever refuses, rerun `big_lama.yaml` in the same job under a `--suffix` and compare against that run.

Figures: `qual_grid` needs `--runs`, since its default is the stage 1 runs. With the default `--order worst`, the gap `c4…-c3…` on LPIPS lists where C4 trails C3 most; `--order best` lists C4's biggest wins.

```bash
python -m src.experiments.inpainting.qual_grid --runs results/inpainting/{big_lama,c3,c4} --name c4_vs_c3_worst \
    --masks pixel_dil5 --sort c4:pixel_dil5:lpips-c3:pixel_dil5:lpips --top 12
python -m src.experiments.inpainting.qual_grid --runs results/inpainting/{big_lama,c3,c4} --name c4_vs_c3_best \
    --masks pixel_dil5 --sort c4:pixel_dil5:lpips-c3:pixel_dil5:lpips --order best --top 12
```

### Experiment 2: Context-aware translation

Everything is in `docs/translation_research/`:

- `preregistration.md`: the plan, frozen before the held-out set was graded.
- `findings.md`: per-bubble blind grading of all systems, and the distillation.
- `context_subsets_findings.md`: which bubbles need context, and whether context helps on them.
- `page_eval_findings.md`: blind page-level comparison, where real context beats shuffled context.
- `context_formats_findings.md`: whole-page translation, the format `best` uses (confirmed on held-out).
- `image_context_findings.md`: the page image as context (scene notes, picture hints, a chapter glossary). Research only: none of it helped reliably, and the pipeline does not use it.

The scripts are in `scripts/translation/`. Candidates, judging packets and grades contain OpenMantra text and stay local; only aggregate tables in `results/translation/research/tables/` are committed.

## Results

### Experiment 1, stage 1: zero-shot text removal on the synthetic test split

296 crops from the 11 Manga109 test titles, scored inside the evaluation region E. All four runs used one NVIDIA P100. LPIPS (lower is better), dilated pixel mask:

| Background (n) | White fill (reference) | Telea (C0) | big-lama (C1) | community LaMa (C2)* |
|---|---|---|---|---|
| white_bubble (92) | 0.001 | 0.001 | 0.002 | 0.054 |
| screentone (64) | 0.558 | 0.440 | 0.126 | 0.107 |
| line_art (102) | 0.411 | 0.381 | 0.169 | 0.150 |
| dark_fill (38) | 0.688 | 0.234 | 0.106 | 0.102 |

\* C2's training data is undocumented and may include Manga109. Background types other than white_bubble come from our rule-based classifier (89% agreement with hand labels).

All metrics, inference masks and 95% paired-bootstrap intervals: `results/inpainting/stage1_synth/table.csv` and `comparisons.csv`. Findings and their interpretation: `docs/exp1_findings.md`. Reproduce with the `run_eval.sbatch` and `compare` commands above.

**Telea on dark fill with the tight mask** (post hoc, decision log E1-54): Telea's average lead over big-lama there (LPIPS 0.261 vs. 0.307) sits on flat black. It is better on all 11 near-uniform crops and on 17 of the 19 flattest, but on only 6 of the other 19. Reproduce with `python -m src.experiments.inpainting.flatness` (CPU, seconds) → `results/inpainting/telea_flatness/`.

### Experiment 1, stage 1: background of real text

Share of real text regions by background type, as labeled by our classifier → corrected by a 100-region hand-check (95% interval):

| Background | Manga109 test (15,338 regions) | OpenMantra (1,346 bubbles) |
|---|---|---|
| white | 87.8% → 96.7% [94.3, 98.4] | 96.0% → 96.7% [96.0, 97.4] |
| screentone | 0.9% → 1.7% [0.8, 3.3] | 1.1% → 1.5% [1.0, 2.2] |
| line art | 10.6% → 0.9% [0.0, 2.5] | 2.7% → 1.7% [0.9, 2.4] |
| dark fill | 0.8% → ~0.8% | 0.1% → ~0.1% |

- **Almost all real text sits on white**, so white-bubble quality decides most of what a reader sees.
- **The white interval leaves out the white label's own precision.** All 25 white hand-check tiles were right, which still allows a precision as low as 87%. That puts white at least 85% (Manga109) and 84% (OpenMantra).
- **The classifier agreed with the hand labels on 79 of 97 regions (81%).** Nearly all of its errors are white regions called line art, caused by leftover strokes of text the detector missed. That confusion differs by dataset, so line art is corrected per dataset.
- **Left out of the shares:** regions too small to label, 540 (3.4%) on Manga109 and 217 (13.6%) on OpenMantra, plus 29 OpenMantra bubbles (1.8%) where the detector found no text block (1,346 + 217 + 29 = 1,592).
- Details and caveats: `docs/exp1_findings.md`.

### Experiment 1, stage 1: zero-shot text removal on real pages

Residual-text score: % of the input page's letters still found as text after inpainting, with 95% paired page-bootstrap intervals. Lower is better. All runs on one NVIDIA P100.

| Dataset | Mask | Telea (C0) | big-lama (C1) | community LaMa (C2)* |
|---|---|---|---|---|
| OpenMantra (214 pages) | pixel dilated 5 px | 0.12 [0.01, 0.25] | 0.27 [0.10, 0.49] | 12.70 [10.61, 14.93] |
| | box | 0.33 [0.13, 0.58] | 1.99 [1.43, 2.65] | 41.68 [38.42, 45.02] |
| Manga109 test (110 pages) | pixel dilated 5 px | 0.30 [0.12, 0.52] | 0.98 [0.67, 1.32] | 4.85 [3.99, 5.81] |
| | box | 0.66 [0.37, 1.00] | 6.06 [5.12, 7.10] | 18.28 [15.70, 21.06] |

\* C2's training data is undocumented and may include Manga109 or OpenMantra. The detector was trained partly on Manga109-s.

- **The score measures whether text is gone, not whether the fill looks right.** In a blind hand-check of 225 regions, readable leftover text appeared on 1 tile, but visible marks or fill artifacts on 55%. The score flags only 24% of those, mostly the community model's text-like marks.
  - So Telea's low score doesn't make it the best remover: its smooth fills look wrong on lines and screentone, which the synthetic results above measure.
- **The community model paints text-like marks into the hole,** most with the box mask, as on the synthetic white bubbles.
- **The dilated pixel mask is best for Telea and big-lama.**
- The tight pixel mask, every metric and all paired differences: `results/inpainting/stage1_real/`. Interpretation and caveats: `docs/exp1_findings.md`.

### Experiment 1, stage 2: fine-tuned LaMa on the synthetic test split

C3 (big-lama fine-tuned on our synthetic train crops with random masks) and C4 (with text masks) after the fixed 9,000-step budget, scored like stage 1 on the same 296 crops on one NVIDIA P100. C1 is stage 1's zero-shot big-lama. LPIPS (lower is better) with 95% paired page-bootstrap intervals for the differences.

Dilated pixel mask (the H1/H2 headline, fixed before any results):

| Background (n) | C1 | C3 | C4 | C3 − C1 (H1) | C4 − C3 (H2) |
|---|---|---|---|---|---|
| white_bubble (92) | 0.0025 | 0.0024 | 0.0018 | −0.0001 [−0.0008, +0.0008] | −0.0006 [−0.0015, +0.0001] |
| screentone (64) | 0.1263 | 0.1160 | 0.1167 | −0.0103 [−0.0162, −0.0053] | +0.0007 [−0.0014, +0.0028] |
| line_art (102) | 0.1694 | 0.1641 | 0.1633 | −0.0054 [−0.0089, −0.0019] | −0.0007 [−0.0032, +0.0015] |
| dark_fill (38) | 0.1063 | 0.0983 | 0.1031 | −0.0081 [−0.0143, −0.0024] | +0.0048 [−0.0002, +0.0111] |
| all (296) | 0.1001 | 0.0950 | 0.0953 | −0.0052 [−0.0071, −0.0033] | +0.0003 [−0.0009, +0.0016] |

Tight (undilated) pixel mask, where leftover stroke edges sit next to the hole:

| Background (n) | C1 | C3 | C4 | C3 − C1 | C4 − C3 |
|---|---|---|---|---|---|
| white_bubble (92) | 0.4350 | 0.3888 | 0.3570 | −0.0463 [−0.0511, −0.0414] | −0.0317 [−0.0406, −0.0232] |
| screentone (64) | 0.0786 | 0.0691 | 0.0603 | −0.0095 [−0.0133, −0.0061] | −0.0088 [−0.0143, −0.0044] |
| line_art (102) | 0.0951 | 0.0888 | 0.0768 | −0.0063 [−0.0093, −0.0035] | −0.0121 [−0.0168, −0.0079] |
| dark_fill (38) | 0.3073 | 0.2982 | 0.2080 | −0.0091 [−0.0156, −0.0024] | −0.0902 [−0.1117, −0.0699] |
| all (296) | 0.2244 | 0.2047 | 0.1772 | −0.0198 [−0.0219, −0.0175] | −0.0275 [−0.0319, −0.0233] |

- **H1 holds:** fine-tuning on manga crops beats zero-shot big-lama on the headline mask, on every art background. White bubbles are already near zero for C1.
- **H2 doesn't hold on the headline mask:** with the text covered plus 5 px, C3 and C4 tie (no background differs significantly).
- **Text masks win with a tight mask:** C4 beats C3 on every background. C1 and C3 redraw grey "ghost text" in the hole; C4 mostly doesn't.
- **Box mask on white bubbles:** C3 leaves faint marks in a few empty bubbles (0.0037 vs. C1 0.0012, n.s.); C4 is cleaner than both (0.0001; C4 − C3 −0.0036 [−0.0078, −0.0006]).
- **4,000 vs. 9,000 steps** (E1-39): the headline changed by at most 0.0014 LPIPS. H1 and H2 on `all`, the tight-mask result and the white-bubble box result already held at 4,000. H1 on screentone did not (C3 − C1 −0.0046 [−0.0112, +0.0016] at 4,000): it reached significance through a screentone gain from 4,000 to 9,000 (C3 −0.0057 [−0.0088, −0.0029]).
- Settings were tuned on C3 and reused for C4 (E1-40). All metrics, masks and intervals: `results/inpainting/stage2_synth/` (9,000), `stage2_synth_step4000/` (4,000), `stage2_synth_4k_vs_9k/`. Interpretation: `docs/exp1_findings.md`. C3 and C4 against the community model C2 (secondary, E1-53): `stage2_synth_vs_c2/`.

### Experiment 1, stage 2: fine-tuned LaMa on real pages

Residual-text score (% of the input page's letters still found as text; lower is better), 95% paired page-bootstrap intervals, one NVIDIA P100. H3 was tested on the pixel and box masks, fixed in advance (decision log E1-37).

| Dataset | Mask | C1 | C3 | C4 | C4 − C3 (H3) |
|---|---|---|---|---|---|
| OpenMantra (214 pages) | pixel | 2.56 | 2.17 | 0.72 | −1.45 [−2.12, −0.88] |
| | box | 1.99 | 2.21 | 0.58 | −1.63 [−2.38, −1.00] |
| | pixel dilated 5 px | 0.27 | 0.22 | 0.24 | +0.02 [+0.00, +0.07] |
| Manga109 test (110 pages) | pixel | 5.73 | 4.83 | 1.87 | −2.96 [−3.86, −2.13] |
| | box | 6.06 | 4.10 | 2.24 | −1.85 [−2.47, −1.27] |
| | pixel dilated 5 px | 0.98 | 0.65 | 0.59 | −0.06 [−0.19, +0.05] |

- **H3 holds:** with the tight and the box masks, C4 leaves far less text-like residue than C3 on both datasets. With the dilated mask every model is already under 1%.
- The score measures whether text is gone, not fill quality (see stage 1). Box-mask numbers are read together with the figures.
- All masks, art types and C3 − C1 / C4 − C1: `results/inpainting/stage2_real/` (4,000 steps: `stage2_real_step4000/`). Interpretation: `docs/exp1_findings.md`. Against C2 (secondary, E1-53): `stage2_real_vs_c2/`.

## Local baseline experiments

See the [local baseline guide](docs/Local_Baselines.md) for the OpenMantra inpainting and manga-image-translator typesetting runs, shared results, and reproduction commands.
