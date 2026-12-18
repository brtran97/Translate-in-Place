# Merge notes: `feature/translation-research` → `main`

For Brandon, who does the merge. Written by Julian (ButterJZ) on 2026-12-17. **Delete this file in the merge
commit or right after it**: it describes the merge, not the project.

## What the branch is

All of Experiment 2 (translation) since the last translation PR, in five commits on top of `90fc614`
(PR #17):

| Commit | What |
|---|---|
| `8437220` | Translation research tooling, pooled blind judging, dev results |
| `8e276a9` | Held-out results, prompt variants, Sugoi distillation |
| `aca4e51` | Page-level context evaluation, whole-page translation, quality modes in the pipeline |
| `abef869` | Page image as context: research only, not adopted |
| (last) | README links, these notes |

It adds about 60 files: `scripts/translation/`, `src/experiments/translation/`, `docs/translation_research/`,
aggregate tables in `results/translation/research/tables/`, `configs/pipeline/final.yaml`, and
`tests/test_translate.py`. It touches three files you also changed: `.gitignore`, `README.md` and
`docs/decision_log.md`.

## Trial merge (done before handing over)

Merged into `origin/main` at `56fe2ea` (PR #30 build history) in a scratch worktree, not committed:

- **No conflicts.** Git auto-merges `.gitignore`, `README.md` and `docs/decision_log.md`.
- **Decision log:** no duplicate IDs; sections stay in order (P, D, S, E1, E2, PL, I). Your E1 entries and my
  E2/PL entries are in separate sections.
- **Tests:** on Julian's machine 46 tests fail or error both on `main` alone and after the merge (the
  same 46: `manga109api` is not installed there and `git` is not on PATH). The merge adds no failure.
  `tests/test_translate.py` (7 tests) passes. Please run `pytest tests` in your environment after merging.

If `main` moves again before you merge, a new conflict is most likely in the same three files.

## How to merge

1. Open a PR from `feature/translation-research` into `main`.
2. Use **"Create a merge commit"** (not squash), so each commit keeps its author.
3. Delete this file (`docs/merge_notes_translation_research.md`) in the PR or right after.

## What changes for the pipeline

- `configs/pipeline/baseline.yaml` is **unchanged** and still uses NLLB. `run_pipeline.py` now builds the
  translator with `build_translator(cfg["translator"], device)`, which reads the same `name: nllb` block, so
  baseline runs behave as before.
- New `configs/pipeline/final.yaml` with `--quality fast | best | nllb`:
  - `fast`: distilled Sugoi (CTranslate2). Needs `models/sugoi_ft/noctx/` (local, not committed; rebuild with
    `scripts/translation/distill_teacher.py` + `train_sugoi.py`).
  - `best`: Hy-MT3-7B through a local llama.cpp server on port 8091, one request per page.
  - `nllb`: the proposal baseline.
- Only `src/pipeline/translate.py` and `src/pipeline/run_pipeline.py` change in `src/pipeline/`. Nothing in
  detection, OCR, masks, inpainting or typesetting changes.

## Things to know

- **`ctranslate2` is not in `requirements.txt`.** `fast` and `best` were run in MIT manga-image-translator's
  environment (`third_party/manga-image-translator/.venv`), which has it. To run `--quality fast` from the
  main environment, `pip install ctranslate2` (and MIT's code in `third_party/`). NLLB needs nothing new.
- **Not in git, by design:** model weights (`models/`), translation candidates, judging packets and grades
  (`results/translation/research/*` except `tables/`). The grades and candidates contain OpenMantra text
  (CC BY-NC). The `.gitignore` lines for this are in the branch.
- **Image experiments are research only.** `scene_notes.py`, `visual_hints.py`, `glossary.py` and the
  `page_vis*` / `page_g*` formats are experiments with a negative result (decision log E2-11, E2-12). The
  pipeline never calls them.
- New decision-log entries from this branch: E2-3 to E2-12 and PL-0. E2-1, E2-2 and PL-1 to PL-5 were
  already on `main`.

## Small follow-ups after the merge (either of us)

1. **Caveat index** at the top of `docs/decision_log.md` has no E2 rows yet. Suggested rows:

   | ID | Caveat |
   |---|---|
   | E2-3, E2-9 | Translation quality is judged by an LLM (blind, both A/B orders), not by people. |
   | E2-8 | Context-need subsets are post hoc on an already graded held-out set (exploratory). |
   | E2-10 | Whole-page translation was chosen on dev and confirmed once on 84 held-out pages from 2 works. |
   | E2-11, E2-12 | Image context was tested with one local 8B vision model only; a stronger model is untested. |

2. **`docs/architecture.md` build history:** add a line for this PR if you keep that list up to date.
3. Optionally add `ctranslate2` to `requirements.txt` under translation.

Questions: Julian.
