# Translate in Place: Project Context

Context for AI coding assistants (Claude Code, Codex) and new collaborators. Keep this file updated as decisions change. It holds the rules and orientation every session needs; reference detail lives in `docs/architecture.md`.

## What this project is

A CS 7150 Deep Learning term project (team of 2, ~5 weeks). We build a pipeline that translates Japanese manga pages into English **in place**: detect text, read it, translate it, erase it from the art, and typeset English back into the bubbles.

Most stages use pretrained models. The research value comes from two controlled experiments, which are the top priority of the whole project.

**Repo description:** Translating Japanese manga into English in place: detect, OCR, translate with bubble context, erase text with fine-tuned LaMa, and re-typeset. CS 7150 Deep Learning project.

## Where things live

| File | Holds | Shared? |
|---|---|---|
| `CLAUDE.md` (this file) | Rules, ownership, experiment designs in brief, conventions | git |
| `docs/architecture.md` | Reference detail: repo structure, datasets and their quirks, the synthetic generator (recipe, notes, split counts), Exp. 1 metric definitions, Explorer HPC and environment, models/checkpoints/training code and gotchas, git details, failure modes, build history | git |
| `docs/decision_log.md` | Every decision, why, and how it shows up in the report; caveat index at the top | git |
| `docs/exp1_findings.md` | Exp. 1 observations and results | git |
| `docs/translation_research/` | Exp. 2 plans and findings (ButterJZ) | git |
| `docs/public_release.md` | What the public release changed and why; open items for ButterJZ | git |
| `README.md` | Setup and the commands to reproduce every experiment | git |
| `plans/status.md` | **Live status:** done, in progress, blocked, next | local only |
| `plans/YYYY-MM-DD-short-name.md` | One plan per task: Goal, Steps, Decisions, Status | local only |

**`plans/status.md` holds the live status of the project:** what's done, what's in progress, what's blocked, and what's next. Read it at the start of a session and update it when a task starts, finishes, or gets blocked. This file (CLAUDE.md) holds the stable context and decisions. status.md holds the current state.

- **`docs/decision_log.md` records every decision: what, why, and how it shows up in the report** (Methods, Caveat, Limitation, ...). It's shared through git, unlike `plans/`, and it's the source for the report's Methods and Limitations sections. **When a task finishes, add the decisions it made** (entry format at the top of the file), in the task's PR or as a docs commit. Also log decisions made in discussion. Mark replaced entries "Superseded by", never delete them, and add any new caveat to the index at the top. Exp. 2 entries are ButterJZ's.
- **When a task changes what `docs/architecture.md` describes** (code layout, data, models, setup), update it in the same PR. Keep live state (in progress, next) out of shared docs: it goes in status.md.
- `plans/` is **gitignored and local only**. It isn't shared through GitHub, so each partner keeps their own copy. Anything both partners need to know goes in GitHub issues/PRs, this file, or `docs/`.

## Ownership (decided 2026-12-03)

- **Text removal (Core experiment 1) and the synthetic dataset generator:** brtran97.
- **Translation (Core experiment 2):** ButterJZ. The design choices for Exp. 2 are theirs; the Exp. 2 section below points to their docs, which are the source for its design, metrics and results.
- Scope is driven by results, not by a fixed cut-off. We decide how far each experiment goes as the numbers come in.

## Pipeline

```
Detection -> OCR -> Translation -> Text removal (inpainting) -> Typesetting
```

| Stage | Approach | Status |
|---|---|---|
| Detection | comic-text-detector (pretrained) | Use as-is |
| OCR | manga-ocr (pretrained) | Use as-is |
| Translation | Quality modes in `configs/pipeline/final.yaml` (`fast`, `best`, `nllb` baseline); see Core experiment 2 | **Core experiment 2** |
| Text removal | OpenCV Telea, big-lama, community manga LaMa, LaMa fine-tuned | **Core experiment 1** |
| Typesetting | Rule-based box fit; shape-aware fit as stretch goal | Baseline, stretch |

Each stage is an interface in `src/pipeline/` (TextDetector, OCR, Translator, Inpainter), so the experiments swap backends without touching the runner.

## Core experiment 1: Text removal

Question: does fine-tuning LaMa on synthetic manga data improve text removal on real manga pages?

- Approaches: (1) OpenCV Telea inpainting, (2) pretrained LaMa (big-lama) zero-shot, (2b) the community manga LaMa zero-shot (see `docs/architecture.md` §6), (3) LaMa fine-tuned on our synthetic dataset
  - Stage 2 conditions: C3 = big-lama fine-tuned with random masks, C4 = with text masks (the controlled pair); C5 (optional) = the community model fine-tuned with text masks. Only the mask sampler differs between C3 and C4 (decision log E1-35, E1-36).
- **Staged (decided 2026-12-03):** text removal stays a core experiment, run in two stages.
  - **Stage 1:** the zero-shot conditions (1), (2), (2b) on the synthetic test set and real pages. Also count how much real text sits on each background type.
  - **Stage 2:** fine-tuning (3), after the generator exists.
  - Both stages run regardless of the stage 1 results. The split only sets the order of work. Stage 1 results inform how stage 2 is analyzed and reported.
- **Evaluation GPU:** every Exp. 1 evaluation runs on a P100 (`submit.sh --gpu p100`); C3 and C4 train on one GPU type (details in `docs/architecture.md` §4).
- **Models:** only hash-verified checkpoints, with the SHA-256 recorded in every run config; the ONNX development baselines (PR #8) are not reported results (§4).
- Ablation: bounding-box mask vs. pixel-level text mask (optionally a dilated pixel mask)
- **Metrics:** synthetic test set: PSNR, SSIM, LPIPS, FID, computed inside the fixed region E = box mask ∪ pixel mask dilated 5 px. Real pages: the residual-text score, which measures whether text is gone, not fill quality (E1-28). Definitions in `docs/architecture.md` §4.
- Report results per background type: white bubble, screentone, line art, dark fill

## Core experiment 2: Context-aware translation

ButterJZ's experiment. Their docs are the source for its design, metrics and results, and they replace the original plan that used to be here (NLLB/mBART with k = 0/2/4 previous bubbles, scored by BLEU/chrF/COMET; decision log P3):

- `docs/decision_log.md`: entries E2-* and PL-0, plus the E2 rows of the caveat index.
- `docs/translation_research/`: `preregistration.md`, `findings.md` and the other plans and findings.
- README, "Translation quality modes": running `--quality fast | best | nllb`.

## Synthetic text-removal dataset (our contribution)

Built from Manga109 so every example has exact ground truth: text-free native 512x512 crops, Japanese text rendered onto them (in a drawn empty bubble for the white-bubble type), the text degraded, the clean crop kept as the target. Code `src/data/synth/`, configs `configs/data/synth_{test,val,train}.yaml`. Recipe, sample format, generator notes, split counts and the background-label caveat: `docs/architecture.md` §3.

Rules:
- **Split train/val/test by manga title**, never by patch, to prevent leakage.
- Everything must be reproducible from a config file and a random seed.
- **Never commit Manga109 or OpenMantra images to git.** Manga109's academic license likely restricts redistribution. We release the generation script, config, and seeds instead. The one exception is the README image `docs/img/example_sheet.jpg`: an OpenMantra page (CC BY-NC 4.0, credited) run through the pipeline (decision log P6).
- **Report caveat:** the art background labels (screentone, line art, dark fill) come from a rule-based classifier (66/74 = 89% agreement with hand labels); white_bubble is exact. See §3 and decision log S-9.

## Datasets and licenses

Manga109 (academic license, `data/manga109/`), OpenMantra (CC BY-NC 4.0, `data/openmantra/`), our synthetic set, and a mock Manga109 for CPU tests. Details and quirks: `docs/architecture.md` §2.

- **Manga109 license (from `readme.txt`):** academic use only. Never transfer the data to a third party, so each partner downloads their own copy under the license. Credit the author ("courtesy of [Author]") for any page shown in the report or slides, and cite Manga109 (the readme lists the papers).
- **OpenMantra:** pages may appear in the report with credit and a citation (Hinami et al., AAAI 2021).

## Environment and Explorer

Full details (partitions, limits, torch pin, storage, packages): `docs/architecture.md` §5.

- Local environment: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt -c constraints.txt` (Python 3.12+). Run tests with `.venv/bin/python -m pytest tests`. torch stays below 2.16, which removed `torch.jit.load` (all LaMa checkpoints are TorchScript).
- `unbabel-comet` lives in a **separate env** (`requirements-comet.txt`); COMET scoring runs as its own step on saved translations.
- **GPU: Northeastern Explorer HPC** (CS 7150 course allocation; both partners have access). Colab is not used. Local machine for code, CPU tests, and small runs (MPS).
- **Live cluster values beat any doc:** the `neu-hpc` skill's 8 h / 12 GB for `courses-gpu` is out of date for this term.
- Never compute on login nodes; `setup_env.sh` re-runs itself via `srun` on `courses`. Call the env's python directly (`$PY`), not via `conda activate`.
- Never `conda init`, no `module load` in `.bashrc`, no `module purge` (drops the internet proxy).
- Claude drives the cluster over `ssh -o BatchMode=yes explorer '<cmd>'` from the user's Mac: submit and monitor batch jobs, read logs, pull results. It can't use interactive shells (`srun --pty`, tmux), and it **asks before submitting jobs** (and before copying data or weights to the cluster).
- The Explorer clone is for running, not committing: `git checkout -- notebooks/` before `git pull` there.
- Long training must checkpoint and resume within 24 h (`courses-gpu`) or 8 h (`gpu`) jobs: use a serial job array (`--array=1-N%1`) and write checkpoints to the course folder, not `/scratch`.
- **Student folders are deleted when the course ends**: copy final checkpoints/results off (HF Hub) before then. Done 2026-12-18 (E1-57): the exports are in the gated `brtran97/translate-in-place-lama`, the 9,000-step training state and the Slurm logs in the private `brtran97/translate-in-place-train-state`.

## Repo, git, and secrets

The repo is **private** while we work on it and will be made **public after the project is submitted**. GitHub makes the entire history public at that point, so anything committed by mistake must be scrubbed from history, not just deleted.

Never commit:
- Dataset images or annotations (Manga109, OpenMantra) or generated synthetic data
- Model weights or checkpoints (GitHub rejects files over 100 MB, and Git LFS quotas are tight). Keep fine-tuned checkpoints in Explorer storage (`$TIP_HOME/checkpoints`); publish final ones to the Hugging Face Hub with a download script. C3/C4: gated Hub repo `brtran97/translate-in-place-lama`, fetched by `scripts/download_models.py --finetuned` (SHA-256 checked; E1-57).
- API keys or tokens. Keys (e.g., for the LLM translation comparison) live in a `.env` file loaded at runtime.

The required `.gitignore` entries are listed in `docs/architecture.md` §7. Start the root-level folders with `/`: a bare `data/` also matches `src/data/`.

Notebooks: strip outputs before committing (use `nbstripout`) to keep diffs clean and avoid merge conflicts.

Workflow: short-lived branches with pull requests so both partners review each other's code; pull before starting work. Phases map to GitHub Milestones with one issue per task.

Before making the repo public (**all done 2026-12-18**; decision log I-7, P6; `docs/public_release.md`):
1. Search the full history for API keys, tokens, images, and weights; scrub anything found. Done: nothing found in any commit, PR ref, issue or comment, so nothing was rewritten (I-7).
2. Make sure the README has setup and reproduction instructions for every experiment. Done: a newcomer quickstart, verified in a fresh clone, plus the per-experiment sections.
3. Only use our own synthetic examples or license-permitted small excerpts as README/demo images. Done: one credited OpenMantra page (CC BY-NC 4.0), nothing derived from Manga109.

The code is Apache-2.0 (`LICENSE`, `NOTICE`); `docs/img/` and quoted dialogue are carved out (P6).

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
4. **Analysis and integration (Week 4):** per-category breakdowns, failure cases. Stage-by-stage error attribution was dropped: each experiment isolates its own stage (decision log P5). The Gradio demo is future work, not part of the submission (P5).
5. **Communication (Week 5):** report (NeurIPS single column, no page limit; P4), 20-minute presentation (given), repo cleanup.

If time runs short, protect the two core experiments. Cut in this order: typesetting stretch, LoRA fine-tuning, FID, human evaluation.

## Known challenges

- Synthetic-to-real domain gap: always evaluate on real pages too.
- Screentone and line art: run inference at native resolution; downscaling destroys screentone.
- Sound effects drawn into the art: out of scope; don't send them to inpainting.
- OpenMantra is small: evaluation only; report significance.
- English is longer than Japanese: fit text to the bubble, not the original text box.
- Errors compound across stages: each experiment isolates its stage and reports its own metrics (P5); the end-to-end effect isn't measured.
- Limited GPU: mixed precision, gradient accumulation, frequent checkpoints so training resumes across 8 h Explorer jobs (serial job array).
- Failure modes seen in the first pipeline run (furigana missed by the detector mask, overlapping English in narrow columns, NLLB loops and dropped subjects, ...): `docs/architecture.md` §8.

Progress so far: `plans/status.md` (live) and `docs/architecture.md` §9 (build history).
