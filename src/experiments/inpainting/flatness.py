"""Does method A beat method B mainly where the clean art under the hole is flat? (Exp. 1, post hoc.)

Report use: on dark fill with the tight pixel mask, Telea (C0) beats big-lama (C1) on average, and its
wins sit on flat black. This script measures that on saved run_eval outputs; nothing is rerun.

For every synthetic test sample of one background type, at one inference mask:
    flatness = standard deviation of the clean target's grey levels inside the inference hole
    gap      = metric(B) - metric(A) for a lower-is-better metric (> 0: A better)
The samples are split at the median flatness, and the near-uniform ones (std below --flat-std) are counted
separately. Spearman's rank correlation relates flatness to the gap. The split was chosen after the
outputs had been seen (decision log E1-54): report it as post hoc.

Writes <out>/per_sample.csv (ids, flatness and both scores; no pixels), <out>/summary.json and
<out>/config.yaml.

Usage:
    python -m src.experiments.inpainting.flatness                     # Telea vs big-lama, dark fill, tight mask
    python -m src.experiments.inpainting.flatness --debug             # first 6 samples -> results/inpainting/flatness_debug
    python -m src.experiments.inpainting.flatness --help
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shlex
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.stats import spearmanr

from src.data.synth.io import load_sample
from src.experiments.inpainting.qual_grid import load_runs, resolve_data_root
from src.experiments.inpainting.run_eval import _check_out_dir, _git_commit, inference_mask

DEFAULT_RUNS = ("results/inpainting/telea", "results/inpainting/big_lama")
DEFAULT_OUT = "results/inpainting/telea_flatness"
LOWER_IS_BETTER = ("lpips", "mae")
FIELDS = ("sample_id", "book", "page", "flatness_std", "a", "b", "gap_b_minus_a")


def flatness(target_rgb: np.ndarray, hole: np.ndarray) -> float:
    """Standard deviation of the target's grey levels (0-255) inside the hole."""
    if not hole.any():
        raise ValueError("empty hole")
    grey = cv2.cvtColor(target_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    return float(grey[hole].std())


def _group(rows: list[dict]) -> dict:
    return {"n": len(rows), "a_wins": sum(r["gap_b_minus_a"] > 0 for r in rows),
            "b_wins": sum(r["gap_b_minus_a"] < 0 for r in rows),
            "mean_a": float(np.mean([r["a"] for r in rows])) if rows else None,
            "mean_b": float(np.mean([r["b"] for r in rows])) if rows else None}


def summarize(rows: list[dict], flat_std: float) -> dict:
    """Median split, near-uniform count and Spearman's rho between flatness and the gap."""
    if len(rows) < 3:
        raise ValueError(f"need at least 3 samples, got {len(rows)}")
    std = np.array([r["flatness_std"] for r in rows])
    gap = np.array([r["gap_b_minus_a"] for r in rows])
    order = np.argsort(std, kind="stable")  # ties by input order (sample id)
    half = len(rows) // 2
    flat = [rows[i] for i in order[:half]]
    rest = [rows[i] for i in order[half:]]
    if np.ptp(std) == 0 or np.ptp(gap) == 0:
        rho = p = None  # undefined for a constant input (e.g. a uniform background): stored as null, not NaN
    else:
        rho, p = (float(v) for v in spearmanr(std, gap))
        rho, p = (v if math.isfinite(v) else None for v in (rho, p))
    return {"all": _group(rows), "flattest_half": _group(flat), "other_half": _group(rest),
            "median_split_std": float(np.median(std)),
            "near_uniform": {"flat_std_below": flat_std, **_group([r for r in rows if r["flatness_std"] < flat_std])},
            "spearman_flatness_vs_gap": {"rho": rho, "p": p}}


def run(run_paths: list[str], out_dir: str | Path, background: str, mask: str, metric: str, flat_std: float,
        data_root: str | None = None, limit: int | None = None, overwrite: bool = False,
        command: str | None = None) -> dict:
    if metric not in LOWER_IS_BETTER:
        raise ValueError(f"--metric must be lower-is-better ({', '.join(LOWER_IS_BETTER)}), got {metric!r}")
    if len(run_paths) != 2:
        raise ValueError("--runs needs exactly two run folders: A B")
    commit = _git_commit()  # before anything is written: rewriting the tracked outputs would read as "-dirty"
    runs = load_runs(run_paths)  # same samples, masks and holes in both
    a, b = runs
    root = resolve_data_root(runs, data_root)
    ids = sorted(sid for (sid, m), row in a.rows.items() if m == mask and row["background"] == background)
    if not ids:
        raise ValueError(f"no {background!r} samples with the {mask!r} mask in {a.name}")
    if limit is not None:
        ids = ids[:limit]
    out = Path(out_dir)
    clear = _check_out_dir(out, overwrite)  # refuses early; the old result is removed only once the new one is ready
    rows = []
    for sid in ids:
        s = load_sample(root / sid)
        if s.background != background:
            raise ValueError(f"{sid}: the run says {background!r}, the sample's meta.json says {s.background!r}")
        hole = inference_mask(s, mask)
        if int(hole.sum()) != a.rows[(sid, mask)]["hole_px"]:
            raise ValueError(f"{sid} [{mask}]: hole has {int(hole.sum())} px, the run recorded "
                             f"{a.rows[(sid, mask)]['hole_px']} (wrong data root?)")
        va, vb = a.rows[(sid, mask)][metric], b.rows[(sid, mask)][metric]
        rows.append({"sample_id": sid, "book": s.meta.get("book"), "page": s.meta.get("page"),
                     "flatness_std": flatness(s.target, hole), "a": va, "b": vb, "gap_b_minus_a": vb - va})
    summary = {"a": a.name, "b": b.name, "background": background, "inference_mask": mask, "metric": metric,
               "post_hoc": True, **summarize(rows, flat_std)}
    text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    if clear:
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "per_sample.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(text, encoding="utf-8")
    cfg = {"runs": [str(p) for p in run_paths], "data_root": str(root), "background": background,
           "inference_mask": mask, "metric": metric, "flat_std": flat_std, "limit": limit,
           "git_commit": commit, "command": command}
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs=2, default=list(DEFAULT_RUNS), metavar=("A", "B"),
                    help="run_eval folders; gap = metric(B) - metric(A)")
    ap.add_argument("--background", default="dark_fill")
    ap.add_argument("--mask", default="pixel", help="inference mask (pixel, pixel_dil<N>, box)")
    ap.add_argument("--metric", default="lpips", choices=LOWER_IS_BETTER)
    ap.add_argument("--flat-std", type=float, default=4.0, help="near-uniform: flatness std below this")
    ap.add_argument("--data-root", default=None, help="sample folder (default: the runs' data.root)")
    ap.add_argument("--out", default=None, help=f"output folder (default {DEFAULT_OUT}, or *_debug with --debug)")
    ap.add_argument("--overwrite", action="store_true", help="replace an earlier result in --out")
    ap.add_argument("--debug", action="store_true",
                    help="first 6 samples only, written to a _debug folder (replaced on every debug run)")
    return ap


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    out = args.out or ("results/inpainting/flatness_debug" if args.debug else DEFAULT_OUT)
    # --debug may replace an earlier debug result, never a real one (as in run_eval)
    overwrite = args.overwrite or (args.debug and Path(out).name.endswith("_debug"))
    command = " ".join(["python -m src.experiments.inpainting.flatness", shlex.join(argv)]).strip()
    s = run(args.runs, out, args.background, args.mask, args.metric, args.flat_std, args.data_root,
            limit=6 if args.debug else None, overwrite=overwrite, command=command)
    nu, fh, oh = s["near_uniform"], s["flattest_half"], s["other_half"]
    print(f"{s['a']} vs {s['b']}, {s['background']}, {s['inference_mask']} mask, {s['metric']} ({s['all']['n']} samples)")
    print(f"  near-uniform (std < {nu['flat_std_below']:g}): {s['a']} better on {nu['a_wins']} of {nu['n']}")
    print(f"  flattest half: {fh['a_wins']} of {fh['n']}, mean {fh['mean_a']:.3f} / {fh['mean_b']:.3f}")
    print(f"  other half:    {oh['a_wins']} of {oh['n']}, mean {oh['mean_a']:.3f} / {oh['mean_b']:.3f}")
    sp = s["spearman_flatness_vs_gap"]
    rho = "undefined (constant input)" if sp["rho"] is None else f"rho {sp['rho']:.2f}, p {sp['p']:.1e}"
    print(f"  Spearman flatness vs gap: {rho}\n-> {out}")


if __name__ == "__main__":
    main()
