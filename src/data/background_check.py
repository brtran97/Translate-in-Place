"""Hand-check the background classifier (src/data/background.py) against human labels.

make:  sample text-block-sized regions from text-free crops of Manga109 *train* titles,
       stratified by predicted label, and write a numbered contact sheet (licensed pixels:
       results/debug/, gitignored) plus a CSV with an empty `true` column.
score: read the CSV after `true` is filled in (w / s / l / d, or the full label; blank = skip,
       x = unclear) and print agreement, the confusion matrix and every disagreement's features.
       The CSV holds only coordinates and labels, no pixels.

Usage:
    python -m src.data.background_check make --n-per-label 25 --out results/debug/background_check
    python -m src.data.background_check score results/debug/background_check/labels.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.data.background import LABELS, classify
from src.data.manga109 import Manga109, load_coo_polygons, split_books
from src.data.synth.generate import colour_frac, free_windows, ink_frac, occupancy

SHORT = {"w": "white", "s": "screentone", "l": "line_art", "d": "dark_fill"}
TILE = 200
CONTEXT = 24


def _tile(img: np.ndarray, box: tuple[int, int, int, int], idx: int, pred: str) -> np.ndarray:
    x0, y0, x1, y1 = box
    h, w = img.shape[:2]
    cx0, cy0 = max(0, x0 - CONTEXT), max(0, y0 - CONTEXT)
    cx1, cy1 = min(w, x1 + CONTEXT), min(h, y1 + CONTEXT)
    t = img[cy0:cy1, cx0:cx1].copy()
    cv2.rectangle(t, (x0 - cx0, y0 - cy0), (x1 - cx0 - 1, y1 - cy0 - 1), (255, 0, 0), 2)
    s = TILE / max(t.shape[:2])
    t = cv2.resize(t, (max(1, round(t.shape[1] * s)), max(1, round(t.shape[0] * s))), interpolation=cv2.INTER_AREA)
    out = np.full((TILE + 20, TILE, 3), 255, np.uint8)
    out[20:20 + t.shape[0], :t.shape[1]] = t
    cv2.putText(out, f"{idx}", (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(out, f"({pred[0]})", (TILE - 34, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1, cv2.LINE_AA)
    return out


def make(manga109_cfg: str, out: Path, n_per_label: int, seed: int, params: dict | None = None,
         split: str = "train", crop: int = 512) -> None:
    m = yaml.safe_load(Path(manga109_cfg).read_text())
    ds = Manga109(m["root"])
    books = split_books(ds.books(), m["split_ratios"], m["split_seed"])[split]
    rng = np.random.default_rng(seed)
    got: dict[str, list] = {lab: [] for lab in LABELS}
    for _ in range(20000):
        if all(len(v) >= n_per_label for v in got.values()):
            break
        book = books[int(rng.integers(len(books)))]
        pages = ds.pages(book)
        page = pages[int(rng.integers(len(pages)))]
        coo = load_coo_polygons(m["root"], book).get(page.index, [])
        wins = free_windows(occupancy(page, coo, m["keepout_margin"]), crop)
        if not len(wins):
            continue
        x, y = wins[int(rng.integers(len(wins)))]
        img = ds.load_image(page)
        c = img[y:y + crop, x:x + crop]
        if ink_frac(c, 128) < 0.03 or colour_frac(c) > 0.01:
            continue
        pw, ph = int(rng.integers(80, 241)), int(rng.integers(80, 241))
        px, py = int(rng.integers(0, crop - pw + 1)), int(rng.integers(0, crop - ph + 1))
        res = classify(c[py:py + ph, px:px + pw], params=params)
        if len(got[res.label]) >= n_per_label:
            continue
        box = (int(x + px), int(y + py), int(x + px + pw), int(y + py + ph))
        got[res.label].append((book, page, box, res))
    items = [it for lab in LABELS for it in got[lab]]
    order = rng.permutation(len(items))  # shuffle so the labeler isn't anchored by groups
    out.mkdir(parents=True, exist_ok=True)
    tiles, rows = [], []
    for i, k in enumerate(order):
        book, page, box, res = items[k]
        tiles.append(_tile(ds.load_image(page), box, i, res.label))
        rows.append({"id": i, "book": book, "page": page.index, "x0": box[0], "y0": box[1], "x1": box[2],
                     "y1": box[3], "pred": res.label, "true": "", "features": json.dumps(res.features)})
    cols = 10
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    grid = np.concatenate([np.concatenate(tiles[r:r + cols], 1) for r in range(0, len(tiles), cols)], 0)
    cv2.imwrite(str(out / "sheet.jpg"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} regions ({ {k: len(v) for k, v in got.items()} }) -> {out}/sheet.jpg, {out}/labels.csv")


def score(path: Path, params: dict | None = None, recompute: bool = False, manga109_root: str | None = None) -> dict:
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)]
    ds = Manga109(manga109_root) if recompute else None
    pairs = []
    for r in rows:
        t = r["true"].strip().lower()
        t = SHORT.get(t, t)
        if t not in LABELS:
            continue
        pred, feats = r["pred"], json.loads(r["features"])
        if recompute:  # re-classify with new thresholds
            page = next(p for p in ds.pages(r["book"]) if p.index == int(r["page"]))
            img = ds.load_image(page)
            res = classify(img[int(r["y0"]):int(r["y1"]), int(r["x0"]):int(r["x1"])], params=params)
            pred, feats = res.label, res.features
        pairs.append((t, pred, r["id"], feats))
    n = len(pairs)
    agree = sum(t == p for t, p, *_ in pairs)
    conf = Counter((t, p) for t, p, *_ in pairs)
    print(f"{agree}/{n} agree ({agree / max(1, n):.0%})")
    print("true \\ pred " + " ".join(f"{lab[:10]:>10s}" for lab in LABELS))
    for t in LABELS:
        print(f"{t[:11]:11s} " + " ".join(f"{conf[(t, p)]:10d}" for p in LABELS))
    for t, p, i, feats in pairs:
        if t != p:
            print(f"  #{i}: true {t}, pred {p}: {feats}")
    return {"n": n, "agree": agree, "confusion": {f"{t}|{p}": c for (t, p), c in conf.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("make")
    a.add_argument("--manga109-config", default="configs/data/manga109.yaml")
    a.add_argument("--out", default="results/debug/background_check")
    a.add_argument("--n-per-label", type=int, default=25)
    a.add_argument("--seed", type=int, default=0)
    b = sub.add_parser("score")
    b.add_argument("csv")
    b.add_argument("--recompute", action="store_true", help="re-classify with the current thresholds")
    b.add_argument("--manga109-root", default="data/manga109")
    args = ap.parse_args()
    if args.cmd == "make":
        make(args.manga109_config, Path(args.out), args.n_per_label, args.seed)
    else:
        score(Path(args.csv), recompute=args.recompute, manga109_root=args.manga109_root)


if __name__ == "__main__":
    main()
