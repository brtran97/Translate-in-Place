# Local baseline experiments

These experiments use OpenMantra development and held-out pages. The repository's main pipeline uses the configurations and entry points documented in the [project README](../README.md).

| Experiment | Notes | Shared results |
|---|---|---|
| Japanese text removal on 24 paired crops | [Error analysis](Baseline_Error_Analysis.md) | [Per-crop metrics](../results/baselines/inpainting/metrics.json), [crop manifests](../configs/baselines/inpainting_manifests/) |
| MIT Japanese-to-English typesetting on Balloon Dream | [Evaluation report](MIT_Typesetting_Evaluation.md) | [Summary](../results/baselines/mit_typesetting/summary.json), [overflow review](../results/baselines/mit_typesetting/overflow_review.json), [MIT config](../configs/baselines/mit/balloon_dream.json) |
| NLLB Japanese-to-English translation on Balloon Dream | [Reproduction command](#nllb-translation-development-run) | [full-book development results](../results/baselines/translation/nllb_balloon_dream_full_dev.json) |

## Local files

- `data/raw/open_mantra/` holds the Japanese pages in the original local layout. The shared pipeline has its own OpenMantra setup under `data/openmantra/`. Follow the dataset acquisition instructions in the project README.
- `data/dev/{clean,input,mask}/` holds the paired crop images. The tracked manifests record source paths, crop coordinates and lettering styles. The working manifests are in `data/manifests/`.
- `models/` holds the two ONNX files. Download the [Big LaMa export](https://huggingface.co/gumka/lama-onnx/resolve/main/lama_fp32.onnx) as `big-lama.onnx` and the [manga LaMa export](https://huggingface.co/mayocream/lama-manga-onnx/resolve/main/lama-manga.onnx) as `lama-manga.onnx`. The published metrics include their SHA-256 hashes.
- `third_party/manga-image-translator/` holds the upstream checkout and its separate environment. The archived baseline uses MIT commit `89d7a8ead7fc6f9b21236a6c51d3854ccfe0acbf`, Python 3.12, `48px` OCR, `lama_large` and Sugoi. For a fresh installation, clone [manga-image-translator](https://github.com/zyddnys/manga-image-translator) there and follow that revision's setup instructions.
- `outputs/` holds the full local benchmark artifacts, including original and translated pages, intermediate images, text exports, review sheets and logs. The `results/baselines/` directory holds the shared numeric results.

## Inpainting

Use a Python environment with Pillow, NumPy, OpenCV and ONNX Runtime. To rebuild the clean crops, crop each manifest's `source_page` to its `crop_box_xyxy` and save it at the manifest's `clean` path. Use the Windows fonts recorded in each manifest to regenerate the synthetic lettering and masks. For example, from the repository root in PowerShell:

```powershell
python scripts/add_text.py 001
python scripts/run_baselines.py
```

Repeat the lettering command for the other sample IDs when generating the full dev set. The baseline discovers all paired images in `data/dev/` and writes its scores and previews to `outputs/baselines/`.

## NLLB translation development run

Install the project dependencies from the [project README](../README.md) and place the official OpenMantra dataset under `data/openmantra/`, with `annotation.json` and the `images/` directory at that level. From the repository root, reproduce the full-book NLLB translations.

```powershell
python -m scripts.run_translation_baseline --book balloon_dream --all-pages --revision f8d333a098d19b4fd9a8b18f94170487ad3f821d --output outputs/translation_baseline/nllb_balloon_dream_full_dev
```

The full-book run scored **314 regions across 36 pages** with **31.31 chrF** and **0.6767 COMET**. Pages `033` and `034` have no annotated Japanese–English pairs.

## Translation evaluation

Use the separate [COMET environment](../requirements-comet.txt) to score saved translations. The same command accepts multiple `--score-only METHOD FILE FIELD` arguments. For Qwen, use the relevant nested field, such as `conditions.0.prediction_en`. The scorer checks matching bubble IDs, source text and references. It reports chrF over every target, failures separately, and COMET-22 over the shared valid subset.

```powershell
python -m scripts.run_heldout_translation_baseline --score-only NLLB outputs/translation_baseline/nllb_balloon_dream_full_dev/predictions.json prediction_en
```

### Final held-out comparison

The two held-out works contain 316 aligned targets over 66 pages. COMET compares the same 290 successful targets for all five methods.
The k=4 and fallback outputs are identical on that subset. Failure counts capture the fallback's effect on coverage.

| Method | chrF ↑ | COMET ↑ | Failed outputs |
|---|---:|---:|---:|
| NLLB | 26.96 | 0.6562 | 0 |
| MIT Sugoi | 36.10 | 0.7567 | 0 |
| Qwen k=0 | 29.28 | 0.7059 | 7 |
| Qwen k=4 | 29.01 | 0.7149 | 20 |
| Qwen k=4 + 回退 | 29.89 | 0.7149 | 1 |

The detailed report and raw predictions are under `outputs/translation_baseline/final_five_way/` in the local benchmark archive.

### Qwen context development and confirmation

Each row uses the COMET subset shared by all conditions for that work. Earlier prompts helped diagnose invalid JSON, Japanese text in the response, and context copied into the target. In the retained numbered prompt, the fallback uses k=0 when the k=4 output fails validation.

| Work | COMET bubbles | Condition | chrF ↑ | COMET ↑ | Failed outputs | Recovered |
|---|---:|---:|---:|---:|---:|---:|
| balloon_dream | 12 | k=0 | 38.96 | 0.7855 | 0 | — |
| balloon_dream | 12 | k=2 | 32.23 | 0.7606 | 3 | — |
| balloon_dream | 12 | k=4 | 36.85 | 0.7540 | 2 | — |
| balloon_dream | 12 | k=4+fallback | 41.20 | 0.7540 | 0 | 2/2 |
| boureisougi | 120 | k=0 | 26.04 | 0.6757 | 4 | — |
| boureisougi | 120 | k=2 | 25.22 | 0.6700 | 13 | — |
| boureisougi | 120 | k=4 | 25.66 | 0.6722 | 18 | — |
| boureisougi | 120 | k=4+fallback | 27.24 | 0.6722 | 1 | 17/18 |
| rasetugari | 148 | k=0 | 27.17 | 0.6765 | 6 | — |
| rasetugari | 148 | k=4 | 27.07 | 0.6838 | 10 | — |
| rasetugari | 148 | k=4+fallback | 27.59 | 0.6838 | 4 | 6/10 |

### Sugoi post-editing feasibility

Sugoi scored 37.95 chrF and 0.7549 COMET on the 172 eligible Balloon Dream drafts. The hand-picked 24-bubble pilot included 12 diagnosed errors and 12 acceptable drafts.

| Method | chrF ↑ | COMET ↑ | Fully fixed | Partly fixed | Made incorrect |
|---|---:|---:|---:|---:|---:|
| MIT Sugoi V4 | 39.77 | 0.7962 | 0 | 0 | 0 |
| Sugoi + Qwen, k=0 | 38.45 | 0.7884 | 0 | 0 | 0 |
| Sugoi + Qwen, k=4 | 41.62 | 0.7970 | 0 | 1 | 0 |

The evidence and individual judgments are in `outputs/translation_baseline/sugoi_postedit_pilot/analysis.md` in the local benchmark archive.

## MIT renderer comparison

The renderer scripts replay an archived baseline. They use the source pages, per-page OCR/translation exports, inpainted images and the run manifest under `outputs/mit_balloon_dream/`. The local archive includes these inputs. The checked-in MIT configuration records the settings used for that upstream run.

For the existing Windows checkout, run the following from the repository root. The first command recreates the three comparison renders. The annotated evaluation then verifies matches against the stored images and extracts their actual line wrapping and letter sizes.

```powershell
Push-Location third_party/manga-image-translator
try {
    & ./.venv/Scripts/python.exe ../../scripts/compare_mit_renderers.py
    & ./.venv/Scripts/python.exe ../../scripts/evaluate_mit_renderers.py
} finally {
    Pop-Location
}
Copy-Item results/baselines/mit_typesetting/overflow_review.json outputs/mit_balloon_dream_renderers/evaluation/
& ./.venv/Scripts/python.exe scripts/summarize_mit_renderer_evaluation.py
```

The `Translate_in_Place_*` documents in this directory preserve the original project planning and handoff history.
