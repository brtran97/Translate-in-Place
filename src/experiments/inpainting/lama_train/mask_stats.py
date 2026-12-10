"""Statistics and a visual check of the stage 2 training masks (C4 text masks vs. C3 random masks).

For every sample of a split and each epoch in 0..epochs-1, draws the C4 and C3 masks exactly as
SynthTrainSet does and reports, per background type: C4 area quantiles, the C3/C4 area ratio, the
share of C3 masks within +-area_tol (over samples whose goal isn't capped), cap cases and sampler
misses separately, C3 bubble masks inside the eroded interior, and C4 masks leaving the interior.
The pass/fail checks use exact counts (not the rounded shares in the summary) and fail on an
empty run.

Writes <out>/config.yaml and <out>/summary.json (small, tracked), and a contact sheet
(input | input + C4 mask in red | target + C3 mask in blue) into a gitignored folder: it shows
Manga109 pixels, so the run refuses to start unless git ignores the sheet path
(qual_grid.check_output_path).

Usage:
    python -m src.experiments.inpainting.lama_train.mask_stats --root data/synth/train --epochs 2
    python -m src.experiments.inpainting.lama_train.mask_stats --root data/synth/test --debug
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

from src.data.synth.generate import _git_commit
from src.data.synth.io import BACKGROUNDS, load_sample, sample_dirs
from src.experiments.inpainting.lama_train.data import check_complete
from src.experiments.inpainting.lama_train.masks import MaskConfig, bubble_region, sample_masks
from src.experiments.inpainting.qual_grid import check_output_path

DEFAULT_OUT = "results/inpainting/stage2_masks"
DEFAULT_SHEET_DIR = "results/debug/stage2_masks"
MIN_WITHIN = 0.95  # verification bar (plan): per background type


def _light(d: Path) -> tuple[np.ndarray, dict]:
    """mask_pixel + meta only (the stats don't need the images), validated like io.load_sample."""
    with Image.open(d / "mask_pixel.png") as im:
        m = np.array(im.convert("L"))
    if not np.isin(m, (0, 255)).all():
        raise ValueError(f"{d}/mask_pixel.png is not 0/255")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    if meta.get("background") not in BACKGROUNDS:
        raise ValueError(f"{d}: meta.json background must be one of {BACKGROUNDS}, got {meta.get('background')!r}")
    return m == 255, meta


def _q(x: list, qs=(5, 25, 50, 75, 95), nd: int = 3) -> dict:
    if not x:
        return {}
    return {f"p{q}": round(float(v), nd) for q, v in zip(qs, np.percentile(np.asarray(x, float), qs))}


def _check_counts(epochs: int, limit: int | None) -> None:
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")


def collect(root: Path, seed: int, epochs: int, cfg: MaskConfig, limit: int | None = None) -> list[dict]:
    _check_counts(epochs, limit)
    rows = []
    for idx, d in enumerate(sample_dirs(root, limit)):
        mp, meta = _light(d)
        bg = meta["background"]
        interior = eroded = None
        if bg == "white_bubble":
            poly = meta["bubble"]["interior_polygon"]
            interior = bubble_region(poly, mp.shape, 0)
            eroded = bubble_region(poly, mp.shape, cfg.bubble_erode_px)
        for epoch in range(epochs):
            m4, i4 = sample_masks(mp, meta, seed, epoch, idx, "c4", cfg)
            m3, i3 = sample_masks(mp, meta, seed, epoch, idx, "c3", cfg)
            r = {"sample_id": d.name, "background": bg, "epoch": epoch, "dilation": i4["dilation"],
                 "crop_px": int(mp.size), "c4_area": i4["area"], "c3_area": i3["area"], "ratio": i3["area_ratio"],
                 "kind": i3["kind"], "capped": i3["capped"], "within": i3["within_tol"],
                 "primitives": i3["primitives"]}
            if interior is not None:
                r["c3_inside"] = not (m3 & ~eroded).any()
                r["c4_leaves_interior"] = bool((m4 & ~interior).any())
            rows.append(r)
    return rows


def summarize(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for r in rows:
        groups[r["background"]].append(r)
        groups["all"].append(r)
    out = {}
    within_ok = {}
    for g in [*BACKGROUNDS, "all"]:
        rs = groups.get(g, [])
        if not rs:
            continue
        free = [r for r in rs if not r["capped"]]
        n_within = sum(r["within"] for r in free)
        if g != "all":
            # exact: at least MIN_WITHIN of the uncapped draws; a type with no uncapped draw fails
            within_ok[g] = bool(free) and n_within >= MIN_WITHIN * len(free)
        s = {
            "n": len(rs),
            "uncapped": len(free),
            "within_tol": n_within,
            "capped": sum(r["capped"] for r in rs),
            "sampler_miss": len(free) - n_within,
            "within_tol_share": round(n_within / max(1, len(free)), 4),
            "ratio_uncapped": _q([r["ratio"] for r in free]),
            "ratio_capped": _q([r["ratio"] for r in rs if r["capped"]]),
            "c4_area_px": _q([r["c4_area"] for r in rs], qs=(0, 5, 50, 95, 100), nd=0),
            "c4_area_frac": _q([r["c4_area"] / r["crop_px"] for r in rs], qs=(5, 50, 95), nd=4),
            "kind_strokes_share": round(sum(r["kind"] == "strokes" for r in rs) / len(rs), 3),
            "primitives_median": float(np.median([r["primitives"] for r in rs])),
        }
        bub = [r for r in rs if "c3_inside" in r]
        if bub:
            s["c3_outside_eroded_interior"] = sum(not r["c3_inside"] for r in bub)
            s["c3_inside_eroded_interior"] = round(sum(r["c3_inside"] for r in bub) / len(bub), 4)
            s["c4_leaves_interior"] = round(sum(r["c4_leaves_interior"] for r in bub) / len(bub), 4)
        out[g] = s
    bub_all = [r for r in rows if "c3_inside" in r]
    checks = {
        "nonempty": bool(rows),
        "within_tol_per_type": bool(within_ok) and all(within_ok.values()),
        "bubble_c3_inside": all(r["c3_inside"] for r in bub_all),
    }
    return {"groups": out, "checks": checks, "min_within_tol_share": MIN_WITHIN}


def contact_sheet(root: Path, seed: int, cfg: MaskConfig, out: Path, n: int = 24, size: int = 256,
                  limit: int | None = None) -> Path:
    check_output_path(out)
    dirs = sample_dirs(root, limit)
    by_bg = defaultdict(list)
    for idx, d in enumerate(dirs):
        by_bg[json.loads((d / "meta.json").read_text(encoding="utf-8"))["background"]].append(idx)
    rnd = random.Random(seed)
    pick = []
    for bg in BACKGROUNDS:
        pool = by_bg.get(bg, [])
        pick += rnd.sample(pool, min(len(pool), max(1, n // len(BACKGROUNDS))))
    rows = []
    for idx in pick:
        d = dirs[idx]
        s = load_sample(d)
        m4, i4 = sample_masks(s.mask_pixel, s.meta, seed, 0, idx, "c4", cfg)
        m3, i3 = sample_masks(s.mask_pixel, s.meta, seed, 0, idx, "c3", cfg)
        a, b = s.input.copy(), s.target.copy()
        a[m4] = (255, 0, 0)
        b[m3] = (0, 90, 255)
        tiles = [cv2.resize(t, (size, size), interpolation=cv2.INTER_AREA) for t in (s.input, a, b)]
        row = np.concatenate(tiles, 1)
        bar = np.full((20, row.shape[1], 3), 255, np.uint8)
        label = (f"{d.name}  {s.background}  d={i4['dilation']}  C4 {i4['area']} px  C3 {i3['kind']} "
                 f"{i3['area']} px  ratio {i3['area_ratio']:.2f}{'  CAPPED' if i3['capped'] else ''}")
        cv2.putText(bar, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        rows.append(np.concatenate([bar, row], 0))
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, 0)).save(out, quality=88)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="a synthetic split, e.g. data/synth/train")
    ap.add_argument("--seed", type=int, default=0, help="training seed (masks depend on it)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="first N samples only (stats and contact sheet)")
    ap.add_argument("--out", default=None,
                    help=f"stats folder, used as given (default {DEFAULT_OUT}; with --debug {DEFAULT_OUT}_debug)")
    ap.add_argument("--sheet", default=None, help=f"contact sheet path (default {DEFAULT_SHEET_DIR}/<split>.jpg); "
                                                  "must be gitignored")
    ap.add_argument("--sheet-n", type=int, default=24)
    ap.add_argument("--no-sheet", action="store_true")
    ap.add_argument("--debug", action="store_true",
                    help=f"40 samples (unless --limit), 1 epoch; default out {DEFAULT_OUT}_debug")
    args = ap.parse_args(argv)

    root = Path(args.root)
    check_complete(root)
    cfg = MaskConfig()
    epochs, limit = args.epochs, args.limit
    out = Path(args.out or DEFAULT_OUT)
    if args.debug:
        epochs, limit = 1, (40 if limit is None else limit)
        if not args.out:
            out = Path(DEFAULT_OUT + "_debug")
    _check_counts(epochs, limit)
    sheet = None
    if not args.no_sheet:
        # fail before any work or output if the sheet would land in a tracked path
        sheet = Path(args.sheet or f"{DEFAULT_SHEET_DIR}/{root.name}{'_debug' if args.debug else ''}.jpg")
        check_output_path(sheet)
    t0 = time.time()
    rows = collect(root, args.seed, epochs, cfg, limit)
    summary = summarize(rows)
    split_cfg = root / "config.yaml"
    split_rec = yaml.safe_load(split_cfg.read_text(encoding="utf-8")) if split_cfg.is_file() else {}
    record = {"root": str(root), "split_git_commit": split_rec.get("git_commit"), "split_seed": split_rec.get("seed"),
              "seed": args.seed, "epochs": epochs, "limit": limit, "n_samples": len(rows) // epochs,
              "mask_config": cfg.to_dict(), "git_commit": _git_commit(), "python": sys.version.split()[0],
              "seconds": round(time.time() - t0, 1)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(record, sort_keys=False))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for g, s in summary["groups"].items():
        print(f"{g:13s} n={s['n']:6d} within={s['within_tol']}/{s['uncapped']} capped={s['capped']} "
              f"ratio p50={s['ratio_uncapped'].get('p50')}"
              + (f" c3_outside={s['c3_outside_eroded_interior']} c4_leaves={s['c4_leaves_interior']}"
                 if "c3_inside_eroded_interior" in s else ""))
    print(f"checks {summary['checks']} -> {out}  ({record['seconds']} s)")
    if sheet is not None:
        print(f"contact sheet -> {contact_sheet(root, args.seed, cfg, sheet, args.sheet_n, limit=limit)}")
    if not all(summary["checks"].values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
