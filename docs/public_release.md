# Public release: what we changed and why

The repo goes public after the course (December 2026). This file records every change made for the release and the choices behind it, so either of us can revisit one later. Both partners agreed to the choices below (2026-12-18). The formal entries are in `docs/decision_log.md`.

**For ButterJZ:** the Exp. 2 parts we touched are listed under "Changes to the translation part". Each one says how to undo it. The design of Exp. 2 stays yours: change any of them in your own commit or PR.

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
| Dependencies | Version constraints (`constraints.txt`) from a fresh install that was tested end to end; comic-text-detector pinned to one commit; SHA-256 for the Comic Neue font; `gradio` and the empty `demo/` folder removed | Reproducible installs. The Gradio demo is future work (decision log P5). |

## Changes to the translation part (Exp. 2)

| File | Change | To undo |
|---|---|---|
| `configs/pipeline/final.yaml` | `translator.quality`: `fast` → `nllb` | Set it back to `fast`. |
| `configs/pipeline/final.yaml` | `translator.best.fallback`: `fast` → `nllb` | Set it back to `fast`. |
| `tests/test_translate.py` | `test_final_config_presets` now expects `nllb` for both | Change the asserts back. |
| `README.md`, "Translation quality modes" | Says `nllb` is the default and `best` falls back to `nllb`; your results and timings are unchanged | Edit the text. |

Why the fallback changed too: `best` builds its fallback translator when it loads. With `fallback: fast`, `--quality best` stops with "model.bin not found" on any machine without `models/sugoi_ft/noctx/`, even before a page is read. In your held-out run, 2 of 626 bubbles used the fallback. The reported numbers come from that run, so they don't change.

Nothing else in your code, scripts, results or docs was edited.

**Open for you:**
- **Hosting the distilled Sugoi** would let newcomers run `--quality fast`. Two things to check first:
  - Sugoi V4's own license terms;
  - its training data: Hy-MT3 translations of Manga109 text, so the same academic-only question as C3/C4.

  The same gated route would work: a gated Hub repo, plus a download step in `scripts/download_models.py`.
- **The `best` column of the example sheet:** see below.

## Example sheet (README image)

`python -m src.pipeline.example_sheet` runs one page through the pipeline and lays out:
- **Top row:** the original page, the page with the text removed (big-lama, default mask), and one English page for each `--quality` mode.
- **Bottom row:** one region close up, for each inpainter (big-lama, C4) and each mask (tight pixel mask, pixel mask + 5 px, box).

The region is picked by rule: the one where big-lama and C4 differ most under the tight mask. The sidecar `sheet.json` records the rule, the choice, the translations, the models' SHA-256 and the commit.

The current image was made on the Mac (MPS) with `--quality nllb` only, because `best` needs the Hy-MT3 server.

### Adding the `best` column (instructions for ButterJZ or his agent session)

1. Pull `main`. Install as the README says. Run `python scripts/download_models.py --datasets --finetuned` (needs `hf auth login` and accepting the Hub repo's terms once).
2. Start the Hy-MT3 server as in the README, "Translation quality modes" (`llama-server ... --port 8091`). Check that `--quality best` works on one page first.
3. Regenerate the whole sheet on the same page and region. Don't paste a column into the old image: detection on another machine can shift boxes by 1–3 px, so every panel should come from one run.

   ```bash
   python -m src.pipeline.example_sheet --image data/openmantra/images/<book>/ja/<page>.jpg \
       --quality nllb best --region <N> --jpg docs/img/example_sheet.jpg
   ```

   `<book>`, `<page>` and `<N>` are in the current `docs/img/example_sheet.json` (`image`, `region.order`). Keeping `--region` fixed keeps the same close-up.
4. Check the sheet: four panels in the top row; the credit line at the bottom; the JPEG under ~400 KB (lower `--jpg-width` if needed).
5. Commit `docs/img/example_sheet.jpg` and the updated `docs/img/example_sheet.json` (copied from `results/pipeline/example_sheet/<book>_<page>/sheet.json`) on a branch, and open a PR. In the PR, say which machine and GPU made it. If the sheet now shows `best`, update the README caption.

The same command with `--quality nllb fast` (or all three) works once the distilled Sugoi is available.
