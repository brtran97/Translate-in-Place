# Experiment 1 (text removal): findings log

Observations from building and running the text-removal evaluation that may be useful for the report or the presentation. Each entry says what was measured, on what data, and how to reproduce it. Entries measured on fake data are marked as such, and need confirming on the real synthetic test set before they're reported as results.

## Reporting conventions

- **Group PSNR comes from the group's mean squared error**, not from averaging per-sample PSNR. Describe it in the report as "PSNR computed from the mean squared error over the group's samples". This is what `summary.json` reports. It keeps exact fills (MSE 0, where per-sample PSNR is undefined) in every group, so every condition is averaged over the same samples.
- **Confidence intervals for PSNR** resample the per-sample errors (MSE), recompute the mean MSE, and convert it to PSNR afterwards. Don't resample per-sample PSNR values.
- **All image metrics are scored inside the fixed per-sample region E** = box mask ∪ pixel mask dilated 5 px, the same for every method and inference mask (see CLAUDE.md, Core experiment 1).

## 2026-12-03: on screentone, a plain white fill beats Telea on MAE

**Status:** observed on fake samples. To be confirmed in stage 1, step 6, where "fill with white" runs as a trivial reference row next to Telea, big-lama and the community manga LaMa.

**What we saw.** We filled text holes on screentone crops in two ways: a correct OpenCV Telea (radius 3), and simply painting the hole white. Over 45 cases (3 dot periods × 5 text placements × 3 inference masks: pixel, pixel + 5 px, box):

| Metric | Telea better | White fill better |
|---|---|---|
| MAE (lower is better) | 1 / 45 | 44 / 45 |
| SSIM (higher is better) | 36 / 45 | 9 / 45 |

**Why.** Screentone is a regular pattern of black dots on white, about 25% black here.
- White fill gets the white 75% of pixels exactly right and misses the black dots by 255: MAE ≈ 0.25 × 255 ≈ 64.
- Telea spreads the surrounding colours inward and blurs the dots into a grey of about 190. Then every pixel is somewhat wrong: white ones by about 65, black ones by about 190. MAE ≈ 0.75 × 65 + 0.25 × 190 ≈ 96.

Pixel-error metrics (MAE, and PSNR, which comes from MSE) reward guessing the majority colour on a texture, even though the result looks wrong: a flat white patch in the middle of a dot pattern. SSIM compares local structure, so it prefers Telea's attempt at continuing the texture.

**Why it matters for the report.**
- It's a concrete reason to report several metrics (MAE/PSNR, SSIM, LPIPS) and not rank methods on pixel error alone.
- It's a reason to break results down by background type: on white bubbles, white fill and Telea are both nearly exact, so the difference only shows on textured backgrounds.
- It's a caution for reading the stage 1 tables: on screentone, a lower MAE doesn't automatically mean a better-looking fill.
- It's a side effect of the decision to score only inside the evaluation region E. That makes the differences visible instead of diluting them across the whole crop.

**Caveats.**
- The data is fake: procedural screentone from `src/data/mock_manga109.py` with simple drawn strokes standing in for text (the test helpers in `tests/test_image_metrics.py`). Real screentone varies in density, angle and gradient, and the proportions will differ.
- The comparison was "Telea vs. white fill". A second check, "Telea vs. leaving the text in", wasn't reliable either: Telea was worse than doing nothing on some box-mask samples (up to 1.55× the MAE on line art). That's another sign that pixel error on textured crops needs care.

**Reproduce** (from the repo root, local `.venv`):

```python
import random, numpy as np
from tests.test_image_metrics import _add_text
from src.data.mock_manga109 import _draw_screentone
from src.eval.image_metrics import eval_region, composite, masked_mae_psnr, masked_ssim
from src.pipeline.inpaint import TeleaInpainter
from src.pipeline.masks import dilate

wins, n = {"mae": 0, "ssim": 0}, 0
for period in (4, 6, 8):
    for seed in range(5):
        g = np.full((128, 128), 255, np.uint8)
        _draw_screentone(g, (0, 0, 128, 128), period=period)
        target = np.repeat(g[:, :, None], 3, 2)
        inp, mask_pixel, mask_box = _add_text(target, 40 + seed * 5, 15 + seed * 3, random.Random(seed))
        E = eval_region(mask_pixel, mask_box)
        for hole in (mask_pixel, dilate(mask_pixel.astype(np.uint8) * 255, 5) > 0, mask_box):
            telea = composite(TeleaInpainter(3).inpaint(inp, hole.astype(np.uint8) * 255), inp, hole)
            white = composite(np.full_like(inp, 255), inp, hole)
            n += 1
            wins["mae"] += masked_mae_psnr(telea, target, E)["mae"] < masked_mae_psnr(white, target, E)["mae"]
            wins["ssim"] += masked_ssim(telea, target, E) > masked_ssim(white, target, E)
print("Telea beats white fill:", {k: f"{v}/{n}" for k, v in wins.items()})
# Telea beats white fill: {'mae': '1/45', 'ssim': '36/45'}
```
