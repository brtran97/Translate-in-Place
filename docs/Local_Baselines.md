# Local baseline experiments

These experiments use the OpenMantra development pages. The repository's main pipeline uses the configurations and entry points documented in the [project README](../README.md).

| Experiment | Notes | Shared results |
|---|---|---|
| Japanese text removal on 24 paired crops | [Error analysis](Baseline_Error_Analysis.md) | [Per-crop metrics](../results/baselines/inpainting/metrics.json), [crop manifests](../configs/baselines/inpainting_manifests/) |
| MIT Japanese-to-English typesetting on Balloon Dream | [Evaluation report](MIT_Typesetting_Evaluation.md) | [Summary](../results/baselines/mit_typesetting/summary.json), [overflow review](../results/baselines/mit_typesetting/overflow_review.json), [MIT config](../configs/baselines/mit/balloon_dream.json) |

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
