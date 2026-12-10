# Translate in Place: Project Context

Context for AI coding assistants (Claude Code, Codex) and new collaborators. Keep this file updated as decisions change.

## What this project is

A CS 7150 Deep Learning term project (team of 2, ~5 weeks). We build a pipeline that translates Japanese manga pages into English **in place**: detect text, read it, translate it, erase it from the art, and typeset English back into the bubbles.

Most stages use pretrained models. The research value comes from two controlled experiments, which are the top priority of the whole project.

**Repo description:** Translating Japanese manga into English in place: detect, OCR, translate with bubble context, erase text with fine-tuned LaMa, and re-typeset. CS 7150 Deep Learning project.

## Live status and plans

**`plans/status.md` holds the live status of the project:** what's done, what's in progress, what's blocked, and what's next. Read it at the start of a session and update it when a task starts, finishes, or gets blocked. This file (CLAUDE.md) holds the stable context and decisions. status.md holds the current state.

- `plans/` also contains one plan per task: `YYYY-MM-DD-short-name.md`, with Goal, Steps, Decisions, and Status.
- **`docs/decision_log.md` records every decision: what, why, and how it shows up in the report** (Methods, Caveat, Limitation, ...). It's shared through git, unlike `plans/`, and it's the source for the report's Methods and Limitations sections. **When a task finishes, add the decisions it made** (entry format at the top of the file), in the task's PR or as a docs commit. Also log decisions made in discussion. Mark replaced entries "Superseded by", never delete them, and add any new caveat to the index at the top. Exp. 2 entries are ButterJZ's.
- `plans/` is **gitignored and local only**. It isn't shared through GitHub, so each partner keeps their own copy. Anything both partners need to know goes in GitHub issues/PRs or in this file.

## Ownership (decided 2026-12-03)

- **Text removal (Core experiment 1) and the synthetic dataset generator:** brtran97.
- **Translation (Core experiment 2):** ButterJZ. The design choices for Exp. 2 are theirs, and the Exp. 2 section below stays as originally planned until they update it.
- Scope is driven by results, not by a fixed cut-off. We decide how far each experiment goes as the numbers come in.

## Pipeline

```
Detection -> OCR -> Translation -> Text removal (inpainting) -> Typesetting
```

| Stage | Approach | Status |
|---|---|---|
| Detection | comic-text-detector (pretrained) | Use as-is |
| OCR | manga-ocr (pretrained) | Use as-is |
| Translation | NLLB / mBART, with and without context; LLM comparison | **Core experiment 2** |
| Text removal | OpenCV Telea, big-lama, community manga LaMa, LaMa fine-tuned | **Core experiment 1** |
| Typesetting | Rule-based box fit; shape-aware fit as stretch goal | Baseline, stretch |

## Core experiment 1: Text removal

Question: does fine-tuning LaMa on synthetic manga data improve text removal on real manga pages?

- Approaches: (1) OpenCV Telea inpainting, (2) pretrained LaMa (big-lama) zero-shot, (2b) the community manga LaMa zero-shot (see Tech stack), (3) LaMa fine-tuned on our synthetic dataset
- **Staged (decided 2026-12-03):** text removal stays a core experiment, run in two stages.
  - **Stage 1:** the zero-shot conditions (1), (2), (2b) on the synthetic test set and real pages. Also count how much real text sits on each background type.
  - **Stage 2:** fine-tuning (3), after the generator exists.
  - Both stages run regardless of the stage 1 results. The split only sets the order of work. Stage 1 results inform how stage 2 is analyzed and reported.
- **Evaluation GPU (decided 2026-12-08):** every Exp. 1 evaluation run, stage 1 and stage 2, runs on a P100 (`submit.sh --gpu p100`), so all conditions are compared on one GPU type. The stage 2 training GPU is chosen separately after the debug fine-tune; C3 and C4 train on the same type.
- **Models:** use only the hash-verified checkpoints listed under Tech stack, and record the checkpoint SHA-256 in every run config. The ONNX exports used in the local 24-crop development baselines (PR #8) are not used for Exp. 1, and those numbers count as development notes, not reported results.
- Ablation: bounding-box mask vs. pixel-level text mask (optionally a dilated pixel mask)
- Metrics on synthetic test set: PSNR, SSIM, LPIPS, FID. **Computed inside the mask** (decided 2026-12-03): the mask is one fixed region per sample, E = box mask ∪ pixel mask dilated 5 px, shared by every method and inference mask so the ablation stays paired and leftover text counts as error. MAE/PSNR on the pixels in E (group PSNR is computed from the group's mean squared error, not averaged per sample, so exact fills still count; bootstrap intervals resample the errors and convert afterwards; say so in the report), SSIM over the mask plus a thin ring, LPIPS on a padded box around the hole, FID on full crops. Every method copies the pixels outside the mask back, so full-crop scores would only dilute the differences and mix in mask size.
- Metric on real pages: residual-text score (decision log E1-21 to E1-25 and E1-28; `src/experiments/inpainting/real_pages.py`). Each input detector block is re-detected on the output (gate: an output block or >= 20 raw text-mask px, set on train pages) and OCR'd on the same crop; letters/digits count, capped at the region's input count; residual ratio = sum out / sum in. Without the gate, manga-ocr reads 40-70% as many letters on clean pages as on the originals. Page set frozen in `configs/data/real_pages.csv`: all 214 OpenMantra pages plus 10 seeded pages per Manga109 test title (110). Bootstrap over pages, per dataset. **It measures whether text is gone, not fill quality** (E1-28): the blind hand-check (2026-12-09, 225 tiles) found readable leftover text on 1 tile but visible marks or fill artifacts on 55%, mostly invisible to the score (it flags 24% of them, mostly C2's text-like marks). So Telea's low score isn't read as "cleaner than big-lama" (its smooth fills look wrong on lines and tone); fill quality comes from the synthetic set.
- Report results per background type: white bubble, screentone, line art, dark fill

## Core experiment 2: Context-aware translation

Question: how much does including previous bubbles (in reading order) improve Japanese-to-English translation, and on which phenomena?

- Approaches: (1) sentence-level, each bubble alone; (2) previous k bubbles prepended, k = 0, 2, 4; (3) LLM prompted with full-page context
- Data: OpenMantra (evaluation only; it is small)
- Optional: LoRA fine-tuning on a larger conversational ja-en corpus (e.g., OpenSubtitles) that preserves line order
- Metrics: BLEU, chrF (sacrebleu), COMET; bootstrap confidence intervals or paired significance tests
- Qualitative: categorize where context helps or hurts (pronouns, dropped subjects, tone)

## Synthetic text-removal dataset (our contribution)

Built from Manga109 so every example has exact ground truth. The text removal owner builds it (see Ownership).

1. Load Manga109 pages and their text-box annotations.
2. Build a keep-out mask from text boxes, expanded by a margin (~16 px).
3. Sample 512x512 crops (optionally multi-scale, resized to 512) that don't overlap the keep-out mask.
4. Filter: reject crops where a text detector still finds text (e.g., unannotated sound effects), reject near-blank crops (low ink), and balance by background type.
5. For the bubble case, draw an empty synthetic bubble first; that image becomes the ground truth.
6. Render Japanese text (mostly vertical) with varied fonts, sizes, weights, and white outlines. Text comes from a public-domain corpus or Manga109 transcriptions.
7. Degrade the text only (decided 2026-12-04): blur the text layer, give the input one JPEG pass, then paste the original back into every 8x8 block the text doesn't touch and everywhere outside the eval region E. The target is the untouched scan, so the input equals it outside E (`outside_tol` 0). Whole-image degradation is only an optional stage 2 training augmentation.

Each sample saves: `input.png` (with text), `target.png` (clean), `mask_pixel.png`, `mask_box.png`, `meta.json` (text, font, size, position, background type).

Generator notes (`src/data/synth/`, config `configs/data/synth_<split>.yaml`; README has the commands):
- Native 512x512 crops, never resized or across the spine. One text block per sample, mostly vertical, laid out per character (Pillow here has no raqm). Fonts: Noto Serif/Sans CJK JP, SHA-256 pinned.
- Test split (decided 2026-12-05): **take every usable window**, capped at 150 per type, max 2 crops per page. The 11 test titles (1,093 pages) have a 512 window clear of text on only 391 pages, most fitting one crop, and the detector rejects about half of the windows, so expect ~60-75 per type (dark_fill lowest). Got 296 (92 / 64 / 102 / 38): the detector rejected 731 windows, and dark areas carry more unannotated text, so dark_fill is the weakest type. **Kept as is (decided 2026-12-08, decision log E1-15):** paired intervals on the stage 1 baselines resolve differences of about 0.01 LPIPS even on dark_fill. Smaller native crops are the way to get more if a stage 2 difference is smaller than that. Filters are never relaxed to fill a type. FID per type is meaningless at this size.
- Quotas: a page supplies min(disjoint free windows, max_crops_per_page) crops; types share each title's supply round by round. A run writes `config.yaml` first with `complete: false` and sets it true at the end.
- Crop filters: comic-text-detector box or >= 300 px of its raw text mask (it boxes neither stylized titles nor handwriting), < 3% ink, colour. Art placements: the classifier's label, <= 85% near-white, 3 of 4 quadrants agree, not across a Manga109 frame edge or inside two frame boxes (slanted panels).
- `src/data/background.py` (white / screentone / line_art / dark_fill) is shared with the background count. Rule-based; screentone = blurs to gray (tone_frac) and evenly (tone_rough). 66/74 agreement with hand labels on train regions (`src/data/background_check.py`).
- **Report caveat: the art background labels are approximate** (user spot-check of the test split, 2026-12-05). Background types other than white_bubble come from the rule-based classifier, which agreed with hand labels on 66 of 74 regions (89%); 26 more of the 100 hand-checked regions were too ambiguous to label at all. Known confusions: screentone vs. line_art (dense hatching blurs to gray), screentone vs. dark_fill (dark textured tone), and faint tone or sparse lines vs. white. The user found arguable screentone/dark_fill and screentone/line_art cases in the generated test split and accepted them. white_bubble is exact by construction (the bubble is drawn). In the report, call the per-type groups "background type as assigned by our classifier", give the agreement figure, and don't read small differences between art types as significant. The hand labels were made with the predicted label visible on each tile.
- **Background count of real text (stage 1, done 2026-12-09; `results/inpainting/background_count/`, `docs/exp1_findings.md`, decision log E1-16 to E1-20):** after the 100-region hand-check correction (line_art corrected per dataset, revised after the PR #18 review), about 97% of real text regions sit on white in both Manga109 test and OpenMantra, at least ~84–85% given that only 25 white tiles were checked (Wilson floor). Screentone, line art and dark fill share the rest: about 3% of regions, 6–8% of text area. On real text regions the classifier agreed with the hand labels on 79/97 (81%), lower than on text-free art (89%). Nearly all of its errors are white regions called line_art, from leftover strokes the detector missed. Report caveats: one labeler with the prediction visible, "white" includes plain paper (not only bubbles), OpenMantra regions come from the detector (1.8% of bubbles had no block), 3.4% / 13.6% of regions too small to label, the white interval excludes the white label's own precision (hence the floor), and dark_fill has no bootstrap interval (Wilson 86–100% agreement). The synthetic test split is 69% art types, so don't present its unweighted "all" average as representative of real pages.
- `meta.json` also stores the bubble's interior polygon (stage 2's C3 random-mask sampler) and the classifier features.
- **Train and val splits (stage 2, 2026-12-09, decision log S-12; 7fe52a9, seed 0, Mac CPU):** `configs/data/synth_{train,val}.yaml` differ from the test config only in split, out_root, and for train the per-type caps (none: every usable window) and `variants_per_window: 3` (3 text renderings per window, ids `<window>v0..v2`, `variant` in meta/manifest only when K>1, so the test split regenerates byte for byte: checked, 1,482 files identical). Quotas, `made_windows` and shortfall count windows; `made` counts samples. Train: 2,493 windows → 7,404 samples (white_bubble 2,205, screentone 1,654, line_art 2,333, dark_fill 1,212), 37 min, 4.0 GB. Val: 352 samples (108 / 88 / 109 / 47), only for training curves and tuning, never reported. The train mix is 71% art types, unlike real pages (~97% white); it's the same for C3 and C4. For a quick train debug use `--debug --books <3-4 titles>` (without `--books` the census still reads 15 pages of all 87 titles). The run records the git commit (with `-dirty` for uncommitted tracked changes) when it starts, so commit before generating and don't edit tracked files until it has started.

Rules:
- **Split train/val/test by manga title**, never by patch, to prevent leakage.
- Everything must be reproducible from a config file and a random seed.
- **Never commit Manga109 or OpenMantra images to git.** Manga109's academic license likely restricts redistribution. We release the generation script, config, and seeds instead.

## Datasets

| Dataset | Use | Access |
|---|---|---|
| Manga109 | Real pages, text annotations, source for synthetic data | Academic license (**granted**; release `Manga109_released_2026_05_21`, full 109 titles) at `data/manga109/`; `manga109api` Python package for annotations |
| OpenMantra | Japanese-English parallel manga with reading order; translation evaluation | Public GitHub release (`mantra-inc/open-mantra-dataset`), **CC BY-NC 4.0**, at `data/openmantra/`; loader in `src/data/openmantra.py`. 5 series, 214 pages (830x1170), 1,592 bubbles, listed in reading order. Its boxes cover the whole bubble, not just the text. The English references are mostly lowercase. Pages may appear in the report with credit and a citation (Hinami et al., AAAI 2021). |
| Synthetic set (ours) | Train and evaluate inpainting | Generated by `src/data/synth/` |
| Mock Manga109 (ours) | CPU tests and development without the licensed data | `python -m src.data.mock_manga109 --out data/manga109_mock`. Same layout and XML schema as Manga109, with procedural images. |

Manga109 notes (checked against the real data):
- Layout: `books.txt`, `annotations/<title>.xml` (latest annotations; older versions sit in `annotations.v20xx...`), `images/<title>/NNN.jpg`. `configs/data/manga109.yaml` points at `data/manga109`.
- 109 books, 10,602 usable pages, 159,598 text boxes. Pages are 1654x1170 two-page spreads, except one 2380x1684 page.
- Quirks the loader handles: each book's XML lists one more page than exists in `images/` (17 pages total, skipped), and 6 boxes sit 1–3 px outside the page (clipped).
- Sound effects and large title text are **not** in the `text` annotations. `annotations_COO/` has polygon outlines of onomatopoeia (the COO dataset). Use them to filter sound effects from synthetic crops and to keep them away from inpainting.
- **License (from `readme.txt`):** academic use only. Never transfer the data to a third party, so each partner downloads their own copy under the license. Credit the author ("courtesy of [Author]") for any page shown in the report or slides, and cite Manga109 (the readme lists the papers).

## Tech stack

- Python 3.10+, PyTorch
- **GPU: Northeastern Explorer HPC** (CS 7150 course allocation; both partners have access). Colab is not used. Local machine for code, CPU tests, and small runs (MPS).
  - `scripts/hpc/`: `config.sh` (per-user values go in the gitignored `config.local.sh`), `setup_env.sh` (conda env `tip`, Jupyter kernel, downloads, `data/` and `checkpoints/` symlinks), `submit.sh` + `run_pipeline.sbatch` (job template), and `interactive.sh`.
  - Follows the CS 7150 course guide. Account `cs7150.202710`; partition `courses-gpu` (P100 12 GB / V100 32 GB, 1 GPU per job, 2 jobs at a time, 24 h max, no memory cap; live `scontrol`/`sacctmgr` 2026-12-03), `courses` for CPU work (24 h max). **Live cluster values beat any doc:** the `neu-hpc` skill's 8 h / 12 GB for `courses-gpu` is out of date for this term. Long training must checkpoint and resume within 24 h (`courses-gpu`) or 8 h (`gpu`) jobs: use a serial job array (`--array=1-N%1`) and write checkpoints to the course folder, not `/scratch`. P100 has no fast bf16, so use fp16 mixed precision.
  - Bigger GPUs: the general `gpu` (8 h) / `gpu-short` (2 h) partitions accept our account (`AllowAccounts=ALL`, no per-user QoS caps) and have A100 (40 or 80 GB; `--a100-80g` forces the single 80 GB node) and H200 (~140 GB), exactly 1 GPU per job, 4 running / 8 submitted on `gpu`. The queue was about 1.5 days on 2026-11-15. `submit.sh --big a100|h200` targets them; keep routine runs on `courses-gpu`.
  - torch is pinned to `2.7.1` / torchvision `0.22.1` from the **cu118** index on Explorer (course-node driver 545 = CUDA <= 12.3, general `gpu` nodes 570 = CUDA <= 12.8; transformers 5 needs torch>=2.6; cu128 wheels lack sm_60/sm_70). The course guide's cu121/2.5.1 is too old for transformers 5. `setup_env.sh` enforces it with a pip constraints file.
  - Never compute on login nodes; `setup_env.sh` re-runs itself via `srun` on `courses`. Call the env's python directly (`$PY`), not via `conda activate`.
  - Storage: everything persistent lives in `/courses/CS7150.202710/students/$USER/tip` (private to you and staff), `chmod 700`, including the env and pip/conda/HF caches. `$HOME` (75 GB) stays nearly empty. `/scratch/$USER` is purged monthly and not backed up, so use it only for big temporary outputs. The course space is 1 TB shared by the class, and **student folders are deleted when the course ends**: copy final checkpoints/results off (HF Hub) before then. Within-cluster copies and `check-quota` run on a compute node.
  - Never `conda init`, no `module load` in `.bashrc`, no `module purge` (drops the internet proxy). IdleBot warns after 15 min of an idle GPU and cancels at 1 h. Routine maintenance: first Tuesday of each month. The `neu-hpc` skill is the reference for cluster practice (verify its numbers live).
  - Login `login.explorer.northeastern.edu` (SSH keys only); transfers go through `xfer.discovery.neu.edu`. Claude can drive the cluster over `ssh -o BatchMode=yes explorer '<cmd>'` from the user's Mac (RC key, no prompts): submit and monitor batch jobs, read logs, pull results. It can't use interactive shells (`srun --pty`, tmux), and it asks before submitting jobs. Logins land on `explorer-01` or `explorer-02`. The Explorer clone is for running, not committing: it has no nbstripout filter (the filter was killed on the login node), so `git checkout -- notebooks/` before `git pull` there.
- Local environment: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`. Run tests with `.venv/bin/python -m pytest tests`.
- `requirements.txt` is unpinned for now. Pin versions once the Explorer environment works.
- Key packages (verify current versions before pinning):
  - `manga-ocr`
  - LaMa (advimman/lama repo, big-lama checkpoint)
  - `transformers`, `peft` (NLLB `facebook/nllb-200-distilled-600M`, mBART-50)
  - `sacrebleu`; `unbabel-comet` lives in a **separate env** (`requirements-comet.txt`): COMET 2.2.x pins transformers<5, numpy<2, torchmetrics<0.11, which conflict with the main env. COMET scoring runs as its own step on saved translations.
  - `lpips`, `torchmetrics` (SSIM, FID)
  - `opencv-python`, `Pillow`, `numpy`
  - `gradio` (demo)
- `python scripts/download_models.py --datasets` fetches comic-text-detector (cloned into `third_party/`, GPL-3.0, never vendored), its weights and big-lama into `checkpoints/`, the community manga LaMa (Sanster's TorchScript file, Exp. 1 C2) into `checkpoints/community/` (all SHA-256 checked), the Comic Neue font, and OpenMantra.
- **LaMa:** the pipeline uses the **TorchScript big-lama export** (`torch.jit.load`). It can't be trained.
  - **Stage 2 training code (decided 2026-12-09; foundation merged in PR #21):** our own PyTorch loop in the `tip` env around upstream LaMa modules. Upstream is `advimman/lama`, Apache-2.0, cloned at `786f5936` into `third_party/lama`, never vendored. We don't use its PL 1.2.9 / Hydra trainer, which needs a 2021 dependency stack.
  - **Weights:** from the official `big-lama-with-discr` checkpoint, which has the discriminator and the perceptual-loss (ResNetPL) weights but no optimizer state. Its generator matches `big-lama.pt`.
  - **C4's losses:** they compare against the hybrid reference (clean target inside the hole, input outside it).
  - **ResNetPL (perceptual loss) in eval mode** with the release's running statistics (decided 2026-12-09, E1-34), although big-lama's own training ran it with batch statistics.
  - Fine-tuned models are exported to TorchScript with the same `forward(img, mask)` wrapper, so `LamaInpainter` loads them unchanged.
  - **Built (PR #21, 2026-12-09):** `python scripts/download_models.py --train` fetches the pinned clone, the `big-lama-with-discr` checkpoint (SHA-256 + CRC32 against the official zip) and the CSAIL encoder (~630 MB; default runs skip it). Code in `src/experiments/inpainting/lama_train/`: `upstream.py` (scoped import shims, restricted unpickler, G/D/ResNetPL builders, FFT fp32 patch), `losses.py`, `export.py`, `check_release.py`.
  - **Training masks and data (stage 2 step 2, 2026-12-09, E1-35/E1-36):** `masks.py`: C4 = pixel text mask dilated by a random 0–8 px (same square kernel as E); C3 = LaMa strokes or boxes (50/50) grown to C4's area within ±10%, paired per (seed, epoch, sample) through a shared dilation draw; primitives start inside the region (crop minus 8 px, or the bubble interior eroded 2 px) and scale with the area left; goal capped at 90% of the region. `data.py`: `SynthTrainSet` indexed by `(epoch, idx)` tuples only (C3 input = the clean target), stateless `StreamSampler` (continuous multi-epoch stream), `advance_cursor` for the resume cursor (computed from consumed samples, so prefetch can't push it ahead), `val_keys`. `mask_stats.py`: on train, 2 epochs, every uncapped C3 mask within ±10% in every type (14,791 of 14,791), ratio p50 0.999, 17 capped draws (0.4% of bubble draws), C3 always inside the eroded interior (`results/inpainting/stage2_masks/`). The training loop isn't written yet.
  - **Release = C1, verified:** the release generator equals `big-lama.pt` tensor for tensor, and reproduces it bit for bit, also through our export (`python -m src.experiments.inpainting.lama_train.check_release`; `results/inpainting/stage2_release_check/summary.json`).
  - **Gotchas:** an exported `.pt`'s SHA-256 changes with `export.py`'s source lines (TorchScript stores them) while its outputs don't, so pin each export from its own sidecar JSON. Train-mode BatchNorm in G at batch 2 raises known-pixel error 0.017 → 0.325 (input for the debug fine-tune's BN comparison).
  - Details: plan `2026-12-09-stage2-training-code.md`; decisions E1-29 to E1-34 and I-4 in the decision log.
- **Community manga LaMa (verified 2026-11-18 by comparing tensors):** big-lama fine-tuned on ~300k manga and anime images. Its training data and masks are undocumented, and it may have seen Manga109 or OpenMantra, so state that caveat wherever it's reported. It's one model in three formats, with all 989 generator tensors bit-identical:
  - `dreMaz/AnimeMangaInpainting` `lama_large_512px.ckpt`: PyTorch pickle, key `gen_state_dict`, SHA-256 `11d30fbb…`. Load with `weights_only=True`.
  - `Sanster/models` release `AnimeMangaInpainting`, `anime-manga-big-lama.pt`: TorchScript, SHA-256 `479d3afd…`.
  - `mayocream/lama-manga` `lama-manga.safetensors`: SHA-256 `a790515e…`. Same key names as `gen_state_dict`.

  None of its tensors match our big-lama. All three files hold the generator only, with no discriminator. The Sanster TorchScript file's outer wrapper is `forward(image, mask)` (it binarizes the mask, then calls an inner module with `(mask, image)`), the same order as our `big-lama.pt` `forward(img, mask)`; checked 2026-12-03. `LamaInpainter` reads the forward's argument names at load and refuses anything but `(img|image, mask)`. Both return the pixels outside the hole unchanged (max diff 0 on CPU and MPS). Downloaded to `checkpoints/community/`.
- **comic-text-detector quirks:** it was **trained partly on Manga109-s**, so detection on Manga109 pages may look better than on unseen manga. It predates NumPy 2 and modern setuptools, so `src/pipeline/detect.py` applies shims (`np.bool8/int0/float_`, a `pkg_resources.parse_version` stand-in). Its import chain needs wandb/onnx/onnxruntime/onnxsim/torchsummary/matplotlib installed; empty placeholder modules break torch. It also calls `logging.basicConfig(INFO)` on import.
- Local Mac: MPS works for LaMa (2 s per page vs. 9 s on CPU), manga-ocr, and NLLB. The detector runs on CPU unless CUDA is available.

## Repo structure

```
translate-in-place/
├── CLAUDE.md
├── README.md                  # setup + how to reproduce every experiment
├── requirements.txt
├── plans/                     # gitignored, local only: status.md (live status) + per-task plans
├── docs/                      # decision_log.md (all decisions + report relevance), exp1_findings.md, partner's notes
├── configs/                   # YAML configs for data generation and each experiment
│   ├── data/manga109.yaml     # dataset root, split ratios/seed, keep-out margin
│   └── pipeline/baseline.yaml # models, mask mode, inpainter, typesetting, demo page selection
├── scripts/download_models.py # fetch external code, weights, font, OpenMantra
├── third_party/               # gitignored: cloned comic-text-detector
├── data/                      # gitignored: raw datasets, generated data
├── checkpoints/               # gitignored: model weights
├── src/
│   ├── pipeline/              # detect, order, ocr, translate, masks, inpaint, typeset, run_pipeline.py
│   │                          #   each stage is an interface (TextDetector, OCR, Translator, Inpainter)
│   │                          #   so the experiments swap backends without touching the runner
│   ├── data/
│   │   ├── manga109.py        # loading pages + annotations, keepout_mask, split_books, load_coo_polygons
│   │   ├── openmantra.py      # loading OpenMantra pages + bubbles (reading order)
│   │   ├── mock_manga109.py   # mock dataset generator (stand-in until license arrives)
│   │   └── synth/             # synthetic dataset generator
│   ├── experiments/
│   │   ├── inpainting/        # baselines, LaMa fine-tuning, mask ablation
│   │   └── translation/       # context-aware inputs, model runs, LLM comparison
│   └── eval/                  # metrics: image metrics, residual-text score, MT metrics
├── notebooks/                 # Open OnDemand (Explorer) notebooks that call into src/
├── results/                   # metric tables (CSV/JSON) and figures; small files only
├── demo/                      # Gradio app
└── tests/                     # small CPU tests for data generation and metrics
```

## Repo, git, and secrets

The repo is **private** while we work on it and will be made **public after the project is submitted**. GitHub makes the entire history public at that point, so anything committed by mistake must be scrubbed from history, not just deleted.

Never commit:
- Dataset images or annotations (Manga109, OpenMantra) or generated synthetic data
- Model weights or checkpoints (GitHub rejects files over 100 MB, and Git LFS quotas are tight). Keep fine-tuned checkpoints in Explorer storage (`$TIP_HOME/checkpoints`); publish final ones to the Hugging Face Hub with a download script.
- API keys or tokens. Keys (e.g., for the LLM translation comparison) live in a `.env` file loaded at runtime.

`.gitignore` must include at least:
```
/data
/checkpoints
/plans/
/results/debug/
/results/pipeline/
/third_party/
/logs/
scripts/hpc/config.local.sh
*.pt
*.pth
*.ckpt
*.safetensors
.env
.ipynb_checkpoints/
wandb/
__pycache__/
```
Start the root-level folders with `/`. A bare `data/` also matches `src/data/`, which would silently drop the loader code from git.

Notebooks: strip outputs before committing (use `nbstripout`) to keep diffs clean and avoid merge conflicts.

Explorer access to the private repo: add an SSH key created on Explorer to your GitHub account (or use a read-only deploy key for this repo). Never paste tokens into notebooks or scripts. `scripts/hpc/config.local.sh` and `logs/` are gitignored. `data` and `checkpoints` are ignored without a trailing slash, so the cluster's symlinks are ignored too.

Workflow: short-lived branches with pull requests so both partners review each other's code; pull before starting work. Phases map to GitHub Milestones with one issue per task.

Before making the repo public:
1. Search the full history for API keys, tokens, images, and weights; scrub anything found.
2. Make sure the README has setup and reproduction instructions for every experiment.
3. Only use our own synthetic examples or license-permitted small excerpts as README/demo images.

If a collaborator uses Codex, copy this file to `AGENTS.md` so both tools share the same context.

## Conventions

- Logic lives in `src/`; notebooks only call into it so results are the same on the laptop, in batch jobs, and in notebooks.
- Every experiment reads a config and writes results to `results/<experiment>/<run_name>/` with the config copied alongside.
- Set and log random seeds for every run.
- Run every condition of an experiment on the same hardware and log the device (and GPU type). The Mac (MPS/CPU) and Explorer (CUDA) runs of the demo differ slightly: boxes shift 1–3 px, which changes OCR on hard regions.
- When timing LaMa (TorchScript), do a few warm-up runs per input size first: the first runs on each new page size are 5–8 s slower while TorchScript optimizes for that size.
- Keep `data/` and `checkpoints/` in `.gitignore`.
- Each script should have a `--help` and a small `--debug` mode that runs on a few samples on CPU.
- Write results as CSV/JSON so tables and plots can be regenerated for the report.

## Milestones

1. **Foundation (Week 1):** repo, environment, dataset access, rough end-to-end pipeline with pretrained models, baseline numbers.
2. **Data and setup (Week 2):** synthetic dataset generator, context-aware translation inputs, evaluation scripts.
3. **Experiments (Week 3):** run both core experiments and the mask ablation; stretch typesetting comparison.
4. **Analysis and integration (Week 4):** per-category breakdowns, failure cases, stage-by-stage error attribution, Gradio demo.
5. **Communication (Week 5):** report (6–8 pages, IEEE/NeurIPS), 20-minute presentation, repo cleanup.

If time runs short, protect the two core experiments. Cut in this order: typesetting stretch, LoRA fine-tuning, FID, human evaluation.

## Known challenges

- Synthetic-to-real domain gap: always evaluate on real pages too.
- Screentone and line art: run inference at native resolution; downscaling destroys screentone.
- Sound effects drawn into the art: out of scope; don't send them to inpainting.
- OpenMantra is small: evaluation only; report significance.
- English is longer than Japanese: fit text to the bubble, not the original text box.
- Errors compound across stages: report per-stage metrics.
- Limited GPU: mixed precision, gradient accumulation, frequent checkpoints so training resumes across 8 h Explorer jobs (serial job array).
- Seen in the first pipeline run (6 pages):
  - The detector's mask misses furigana and small ・・・ dots, so they survive inpainting. This is a target for the mask ablation.
  - Adjacent narrow vertical columns get overlapping English, because the 20%-expanded boxes collide.
  - Large handwritten author-note blocks get merged into one region and OCR'd as garbage.
  - NLLB loops on short exclamations without `no_repeat_ngram_size`, and invents text for punctuation-only bubbles, which are now passed through unchanged.
  - Sentence-level NLLB drops subjects and context. Example: 店長っ皮むきはボクに任せてね came out as "I'll take care of the store manager!".

## First tasks

See `plans/status.md` for current progress.

1. ~~Create the folder structure, `.gitignore`, `requirements.txt`, `.env.example`, `nbstripout` setup, README skeleton.~~ Done (PR #1).
2. ~~Write `src/data/manga109.py` to load pages and text boxes.~~ Done (PR #2), and checked on the real Manga109.
3. ~~Wire up a minimal `run_pipeline.py` with pretrained detection, OCR, NLLB, LaMa, and simple box-fit typesetting.~~ Done (`feature/run-pipeline`). Known failure modes are listed under "Known challenges".
4. ~~Add the OpenCV Telea baseline and image metrics (PSNR, SSIM, LPIPS).~~ Done (PR #12); big-lama (C1) and the community manga LaMa (C2) configs followed in PR #13.
5. ~~Start the synthetic data generator with a `--debug` mode that produces ~20 samples for visual inspection.~~ Done (PR #14). Test split generated 2026-12-05 at d12fce5 (seed 0, 4.5 min on CPU): 296 samples, white_bubble 92, screentone 64, line_art 102, dark_fill 38. Stage 1 tooling followed (PR #15: white-fill reference row, page-level paired bootstrap `compare.py`, `run_eval.sbatch`; PR #16: evaluation pinned to P100). Stage 1 synthetic results 2026-12-08 (Explorer job 12513245, P100): `results/inpainting/stage1_synth/`, findings in `docs/exp1_findings.md` (C2 draws stray marks into empty bubbles; a tight pixel mask makes LaMa redraw the text). Background count done 2026-12-09 (`results/inpainting/background_count/`; ~97% of real text on white after the hand-check correction, at least ~84–85%). Residual-text runner built 2026-12-09 (PR #19). Real-page run of C0–C2 done 2026-12-09 (Explorer job 12523210, P100; `results/inpainting/stage1_real/`): C2 with the box mask leaves the most text-like residue (41.7% OpenMantra, 18.3% Manga109), pixel_dil5 is best for C0/C1, and the blind hand-check shows the score measures removal, not fill quality (E1-25, E1-28). Qualitative-grid script done 2026-12-09 (PR #20; figures in the gitignored `results/debug/qual_grid/`). Stage 1 is measured; its report write-up remains. Stage 2 training-code foundation merged 2026-12-09 (PR #21; see Tech stack). Stage 2 step 2 done 2026-12-09 (PR #22): train/val splits (7,404 / 352 samples) and the C3/C4 mask samplers + dataset (see Generator notes and Tech stack). Next: step 3 (debug fine-tune, which writes the training loop with resume; splits and `third_party/lama` must be copied to Explorer first, ask before copying); live state in `plans/status.md`.
