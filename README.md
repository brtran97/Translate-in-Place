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

### External dependencies

- **comic-text-detector:** TODO: clone instructions and weights download
- **LaMa (big-lama):** TODO: clone instructions and checkpoint download

### Datasets (not included in this repo)

- **Manga109:** requires an academic license application. Place it under `data/manga109/`. TODO: expected layout
- **OpenMantra:** TODO: download instructions, place under `data/openmantra/`

## Repo structure

```
configs/       YAML configs for data generation and experiments
src/pipeline/  detection, ocr, translate, inpaint, typeset, run_pipeline.py
src/data/      Manga109 loading, synthetic dataset generator (synth/)
src/experiments/  inpainting and translation experiments
src/eval/      image metrics, residual-text score, MT metrics
notebooks/     Colab notebooks that call into src/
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
