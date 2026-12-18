# Public release: what we changed and why

The repo goes public after the course (December 2026). This file records every change made for the release and the choices behind it, so either of us can revisit one later. **It is temporary:** once ButterJZ's translator changes below are merged, it gets deleted (last item of "Done when"). The lasting record is the decision log, and this file stays in the git history. Both partners agreed to the choices below (2026-12-18). The formal entries are in `docs/decision_log.md`: P6 (license, history, docs, README image), E1-57 (the Hub repos), PL-6 (pipeline defaults; supersedes part of PL-0), I-7 (history scrub), I-8 (dependencies).

**For ButterJZ:** brtran97 asks you to make one of your translators (`fast` or `best`) runnable from the README, and to rebuild the README's demo image with it in place of NLLB. That is the next section; "Done when" at its end lists everything that changes. The Exp. 2 parts we touched for the release are listed under "Changes to the translation part", each with how to undo it. The design of Exp. 2 stays yours: change any of it in your own commit or PR.

## High priority for ButterJZ: one of your translators in the public pipeline and the demo

brtran97, reading the example sheets (2026-12-18): NLLB's English is clearly poor, even to a reader with limited Japanese. It matches your Exp. 2 results, where NLLB is the weakest system. From the demo page (`rasetugari` page 003, OpenMantra):

| Japanese | NLLB |
|---|---|
| また在藤の奴が一人でやっちまったらしい | It looks like the guy from Fujitsu did it all by himself. (the name 在藤 read as "Fujitsu") |
| なんという怨嗟だ | What a complaint. (怨嗟 is a grudge or bitter hatred) |
| さすがは大陰陽師家出身の羅刹狩り | I'm from the Yang Dynasty. (roughly "As expected of a rasetsu hunter from a great onmyoji family") |

NLLB is the default only because it is the one mode a fresh clone can run. **Goal:** a newcomer can run one of your translators from the README, and the README's demo sheet shows its English instead of NLLB's. Two routes; pick one or both:

1. **Publish the distilled Sugoi (`--quality fast`)**, the better fit for a default: it runs on a CPU in under 1 s per page.
   - First check Sugoi V4's license terms and the training data (Hy-MT3 translations of Manga109 text, the same academic-only question as C3/C4).
   - If it can go up, use a gated Hub repo like C3/C4's.
   - Add a SHA-256-checked download step to `scripts/download_models.py` (`fetch_finetuned` is a model to copy).
   - Make `fast` run from the main env. Today it needs `ctranslate2` and MIT's manga-image-translator, set up by hand (decision log I-6). Either document the install steps in the README, or remove the dependency on manga-image-translator for inference.
   - Then set `translator.quality` back to `fast` in `final.yaml`, with `best.fallback: fast` if you like.
2. **Make `best` easy to set up:**
   - a download step for the Hy-MT3-7B GGUF (check its license first);
   - the llama.cpp install and server command in the README;
   - the GPU memory it needs (about 9.5 GB).
   Since `best` needs a GPU and a server, it suits an "upgrade" section better than the default.

**Then rebuild the README demo** with your translator and replace NLLB's column. Steps: "Adding your translator's column" below, with `--quality fast` and/or `--quality best` (keep `nllb` only if you want the comparison visible). Update the README quickstart and this file to match.

**Where the weights go:** the C3/C4 repo belongs to brtran97's Hugging Face account. Publish the distilled Sugoi in a gated repo under your own account (copy the C3/C4 model card and terms as a template: https://huggingface.co/brtran97/translate-in-place-lama), or ask brtran97 to host it. Create the repo private, upload, check the Hub's SHA-256 against your pins, then switch on the gate and make it public, so the weights are never public without the gate.

**Done when** (one PR, reviewed by brtran97):
- [ ] A newcomer gets your translator from the README alone. For `fast`: a SHA-256-checked download in `scripts/download_models.py`, and no hand setup of manga-image-translator, or its exact steps in the README. For `best`: the model download and server steps.
- [ ] `configs/pipeline/final.yaml`'s `translator.quality` (and `best.fallback`, if you change it) set to your choice; `tests/test_translate.py::test_final_config_presets` updated.
- [ ] README updated together:
  - the quickstart command (use `--config configs/pipeline/final.yaml` if the default stays in `final.yaml`);
  - the "Note on translation quality" near the top;
  - the image caption;
  - "Translation quality modes";
  - a row in "Licenses" for every model a newcomer now downloads (Sugoi V4's terms, Hy-MT3's).
- [ ] `docs/img/example_sheet.jpg` and `.json` rebuilt with your mode(s) (steps below).
- [ ] Tested like the release: a fresh clone in a new folder, a new venv, an empty `HF_HUB_CACHE`, README commands only, on `data/openmantra/images/rasetugari/ja/003.jpg`. Report each step's result and time in the PR.
- [ ] `pytest tests` passes.
- [ ] A decision-log entry (your E2 area, or PL) that supersedes the translation part of PL-6.
- [ ] **Last step, after your changes are merged: delete `docs/public_release.md`** in a small follow-up commit or PR. In the same commit, remove or reword the references to it:
  - `CLAUDE.md`: the row in "Where things live", and the file name in the "Before making the repo public" line;
  - `README.md`: the "Note on translation quality", the `fast` bullet in "Translation quality modes", the `docs/` line in "Repo structure";
  - `configs/pipeline/final.yaml`: the comment above `translator.quality`;
  - `docs/architecture.md`: the repo-structure line, the "Public release" bullet in §6, the build-history sentence in §9.

  Leave the `Source:` fields of decision-log entries P6 and PL-6 as they are: they are history, and the file stays in git. Check with `git grep public_release` that nothing else points to it.

**If you use an AI assistant:**
- Have it read `CLAUDE.md` first (copy it to `AGENTS.md` for Codex), then this file and `docs/translation_research/findings.md`.
- The repo is public: anything committed is published at once. Never commit weights, tokens, `.env`, or dataset images or text beyond the credited demo image.
- Work on a branch and open a PR for brtran97 to review.
- Ask before uploading anything to the Hub or making a Hub repo public.

## Choices

| Topic | Choice | Why |
|---|---|---|
| Repo license | Apache-2.0 (`LICENSE`), plus a `NOTICE` that credits the LaMa code we adapted | The two files adapted from LaMa (`lama_train/losses.py`, `masks.py`) are Apache-2.0 already. Apache-2.0 is compatible with GPL-3.0, the license of comic-text-detector and manga-image-translator. Those two are cloned at run time, never included in the repo. Anyone who distributes them together with our code must follow GPL-3.0. |
| Git history | Kept as is | The full scrub found nothing to remove: no keys, tokens, personal paths, dataset images or transcriptions. Commit author emails stay visible in the history. Rewriting would change every commit id, including the ones recorded in results and model exports, and GitHub would still keep the old commits under each PR. |
| Docs | Public as they are, including the planning notes and analysis docs in Chinese | They are part of the research record. |
| Report | Not linked for now | It was written for the course. |
| Fine-tuned inpainters C3/C4 | On the Hugging Face Hub, **gated with automatic approval**: users accept academic, non-commercial terms, then download | They were trained on crops from Manga109, whose license allows academic use only. Uploaded: the 9,000-step finals and the 4,000-step intermediate exports (both reported), each with its sidecar JSON, plus a model card. Not uploaded: the full training checkpoints (generator, discriminator and optimizer state). |
| Default inpainter | big-lama (unchanged). C3/C4 are options: `--inpainter c3` / `c4` | With the pipeline's default mask (pixel mask dilated 5 px), C1, C3 and C4 score about the same, and big-lama needs no Hub login. C4 is much better with tight masks (`--dilate 0`). |
| Default translator for newcomers | `nllb` (see below) | It's the only mode that runs from a fresh clone. |
| README | Rewritten for a newcomer: summary, setup, a one-command quickstart, hardware notes, then the existing reproduction sections | Goal of the release. |
| README image | One OpenMantra page run through the pipeline (`docs/img/example_sheet.jpg`), credited on the image | OpenMantra is CC BY-NC 4.0, which allows non-commercial sharing and adaptation with credit. This is the one exception to "never commit OpenMantra images". Nothing derived from Manga109 is shown, including our synthetic crops, whose art comes from Manga109. |
| Dependencies | Version constraints (`constraints.txt`) from a fresh install that was tested end to end (Python 3.12+); torch capped below 2.16; comic-text-detector pinned to one commit; SHA-256 for the Comic Neue font; `gradio` and the empty `demo/` folder removed | Reproducible installs. The clean install pulled torch 2.16, which removed `torch.jit.load`, and every LaMa checkpoint is TorchScript. The Gradio demo is future work (decision log P5). |

## Changes to the translation part (Exp. 2)

| File | Change | To undo |
|---|---|---|
| `configs/pipeline/final.yaml` | `translator.quality`: `fast` → `nllb` | Set it back to `fast`. |
| `configs/pipeline/final.yaml` | `translator.best.fallback`: `fast` → `nllb` | Set it back to `fast`. |
| `configs/pipeline/final.yaml`, `src/pipeline/translate.py` | New `translator.best.fallback_device: cpu`: `build_translator` loads a preset's fallback on that device (default: the pipeline's device, as before) | Delete the line. With `fallback: fast`, the CPU is fine too (under 1 s per page). |
| `tests/test_translate.py` | `test_final_config_presets` now expects `nllb` for both and `fallback_device: cpu`; new `test_fallback_device` | Change the asserts back. |
| `README.md`, "Translation quality modes" | Says `nllb` is the default and `best` falls back to `nllb`; your results and timings are unchanged | Edit the text. |

Why the fallback changed too: `best` builds its fallback translator when it loads. On a GPU that would put NLLB (~2.5 GB) next to the ~9.5 GB llama.cpp server, so the fallback loads on the CPU, where NLLB takes about 380 ms per bubble on the few bubbles it gets. With `fallback: fast`, `--quality best` stops with "model.bin not found" on any machine without `models/sugoi_ft/noctx/`, even before a page is read. In your held-out run, 2 of 626 bubbles used the fallback. The reported numbers come from that run, so they don't change.

Nothing else in your code, scripts, results or docs was edited (in `translate.py`, only the one-line `fallback_device` lookup in `build_translator` and its docstring).

**Open for you:** see "High priority for ButterJZ" at the top (your translator in the public pipeline and the demo), then the example sheet's `best` column below.

## Example sheet (README image)

`python -m src.pipeline.example_sheet` runs one page through the pipeline and lays out:
- **Top row:** the original page, the page with the text removed (big-lama, default mask), and one English page for each `--quality` mode.
- **Bottom row:** one region close up, for each inpainter (big-lama, C4) and each mask (tight pixel mask, pixel mask + 5 px, box).

The region is picked by rule: the one where big-lama and C4 differ most under the tight mask. The sidecar `sheet.json` records the rule, the choice, the translations, the models' SHA-256 and the commit.

The current image (`rasetugari` page 003, close-up region 1) was made on the Mac (MPS) with `--quality nllb` only, because `fast` isn't published and `best` needs the Hy-MT3 server. Replacing NLLB there is the high-priority item above.

### Adding your translator's column (instructions for ButterJZ or his agent session)

1. Pull `main`. Install as the README says. Run `python scripts/download_models.py --datasets --finetuned` (needs `hf auth login` and accepting the Hub repo's terms once).
2. Make your mode run: for `fast`, the distilled Sugoi in `models/sugoi_ft/noctx/` (or wherever your download step puts it); for `best`, the Hy-MT3 server as in the README, "Translation quality modes" (`llama-server ... --port 8091`). Check that `run_pipeline --config configs/pipeline/final.yaml --quality <mode>` works on one page first.
3. Regenerate the whole sheet on the same page and region. Don't paste a column into the old image: detection on another machine can shift boxes by 1–3 px, so every panel should come from one run.

   ```bash
   python -m src.pipeline.example_sheet --image data/openmantra/images/<book>/ja/<page>.jpg \
       --quality fast best --region <N> --jpg docs/img/example_sheet.jpg   # your modes; add nllb to compare
   ```

   `<book>`, `<page>` and `<N>` are in the current `docs/img/example_sheet.json` (`image`, `region.order`). Keeping `--region` fixed keeps the same close-up.
4. Check the sheet: one English panel per mode in the top row; the credit line at the bottom; the JPEG under ~400 KB (lower `--jpg-width` if needed).
5. Commit `docs/img/example_sheet.jpg` and the updated `docs/img/example_sheet.json` (copied from `results/pipeline/example_sheet/<book>_<page>/sheet.json`) on a branch, and open a PR. In the PR, say which machine and GPU made it. Update the README caption to name the modes shown.
