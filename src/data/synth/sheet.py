"""Contact sheet of synthetic samples for visual inspection (licensed pixels: keep under results/debug/).

One row per sample: input | target | masks (pixel mask red, box outline green, eval region E
tinted blue, on the input) | |input - target| x4. The label above the row gives the sample id,
background type, classifier label and degradation.

Usage:
    python -m src.data.synth.sheet --root data/synth/test_debug --out results/debug/synth/test_debug.jpg [--n 40 --seed 0]
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from src.data.synth.io import load_sample, sample_dirs
from src.eval.image_metrics import eval_region


def _row(s, size: int) -> np.ndarray:
    E = eval_region(s.mask_pixel, s.mask_box)
    ov = s.input.astype(np.float32)
    ov[E] = 0.6 * ov[E] + 0.4 * np.array([80, 140, 255])
    ov[s.mask_pixel] = [255, 0, 0]
    ov = ov.astype(np.uint8)
    ys, xs = np.nonzero(s.mask_box)
    cv2.rectangle(ov, (int(xs.min()), int(ys.min())), (int(xs.max()), int(ys.max())), (0, 200, 0), 1)
    diff = np.clip(np.abs(s.input.astype(np.int32) - s.target.astype(np.int32)) * 4, 0, 255).astype(np.uint8)
    tiles = [cv2.resize(t, (size, size), interpolation=cv2.INTER_AREA) for t in (s.input, s.target, ov, diff)]
    row = np.concatenate(tiles, 1)
    m = s.meta
    d = m.get("degradation") or {}
    label = (f"{s.sample_id}  {m['background']}  clf={m.get('classifier', {}).get('label')}  "
             f"{m.get('font', {}).get('file', '')} {m.get('font_px')}px  {m.get('style', {}).get('name')}  "
             f"blur={d.get('blur_sigma')} jpeg={d.get('jpeg_quality')}")
    bar = np.full((22, row.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return np.concatenate([bar, row], 0)


def contact_sheet(root: str | Path, out: str | Path, n: int | None = None, seed: int = 0, size: int = 256) -> Path:
    dirs = sample_dirs(root)
    if n is not None and n < len(dirs):
        dirs = sorted(random.Random(seed).sample(dirs, n))
    height = len(dirs) * (size + 22)
    if height > 65000:
        raise ValueError(f"{len(dirs)} rows make a {height} px tall sheet (JPEG allows 65535); pass n / --n")
    if not dirs:
        raise ValueError(f"no samples in {root}")
    sheet = np.concatenate([_row(load_sample(d), size) for d in dirs], 0)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise RuntimeError(f"could not write {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=None, help="random subset of this many samples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=256, help="tile size in px")
    args = ap.parse_args()
    print(contact_sheet(args.root, args.out, args.n, args.seed, args.size))


if __name__ == "__main__":
    main()
