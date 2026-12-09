"""Compare run_eval runs with a paired, page-level bootstrap (Experiment 1).

Reads the per_sample.csv of several finished runs (same samples, same evaluation regions and holes,
same device and GPU, every sample with its Manga109 book and page), and writes 95% bootstrap intervals for every run x inference mask x background,
plus paired differences:
    (a) between runs, at each inference mask: B - A for every pair, A listed earlier in --runs
    (b) between inference masks, within each run (H4): later mask - earlier mask
Background groups are the four types plus "all". Resampling unit: the Manga109 page, within each
background type (decided 2026-12-05; see src/eval/bootstrap.py). Group PSNR comes from the mean
MSE, as in run_eval's summary.json. No multiple-comparison correction is applied.

Outputs (in --out):
    config.yaml        the arguments as run
    table.csv          run, inference_mask, background, metric, n, n_pages, estimate, ci_low, ci_high
    comparisons.csv    kind, a, b, run, inference_mask, background, metric, a_estimate, b_estimate,
                       diff (b - a), ci_low, ci_high, excludes_zero, favours ("a" / "b" / "" when the
                       interval includes 0). kind "run": a, b are runs, compared at inference_mask.
                       kind "mask": a, b are inference masks, compared within run.
    summary.json       input runs (inpainter, role, caveat, SHA-256, device, GPU, commit, max pred_outside_maxdiff),
                       group sizes, and median interval widths per background (written last)

Usage:
    python -m src.experiments.inpainting.compare \\
        --runs results/inpainting/{white_fill,telea,big_lama,community_lama} --out results/inpainting/stage1_synth
    python -m src.experiments.inpainting.compare --runs ... --debug   # 200 replicates, <out>_debug
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml

from src.eval.bootstrap import LOWER_IS_BETTER, diff_replicates, interval, replicates, cluster_weights

METRICS = ("mae", "psnr", "ssim", "lpips")
TABLE_FIELDS = ("run", "inference_mask", "background", "metric", "n", "n_pages", "estimate", "ci_low", "ci_high")
COMP_FIELDS = ("kind", "a", "b", "run", "inference_mask", "background", "metric", "a_estimate", "b_estimate",
               "diff", "ci_low", "ci_high", "excludes_zero", "favours")


class Run:
    """One finished run_eval folder."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not (self.path / "summary.json").is_file():
            raise FileNotFoundError(f"{self.path}: no summary.json, so the run is missing or incomplete")
        self.summary = json.loads((self.path / "summary.json").read_text(encoding="utf-8"))
        self.name = self.summary.get("run_name") or self.path.name
        with open(self.path / "per_sample.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"{self.path}: per_sample.csv has no rows")
        self.rows = {(r["sample_id"], r["inference_mask"]): r for r in rows}
        if len(self.rows) != len(rows):
            raise ValueError(f"{self.path}: duplicate sample x inference mask rows")
        self.masks = list(self.summary["inference_masks"])
        self.samples = sorted({sid for sid, _ in self.rows})
        expected = {(s, m) for s in self.samples for m in self.masks}
        if set(self.rows) != expected:
            gap = sorted(expected - set(self.rows))[:3] or sorted(set(self.rows) - expected)[:3]
            raise ValueError(f"{self.path}: rows don't cover every sample x inference mask exactly once (e.g. {gap})")
        # The page is the resampling unit (decided 2026-12-05). No silent fallback to single crops:
        # per_sample.csv files written before book/page existed have to be rerun.
        no_page = [r["sample_id"] for r in rows if r.get("book") in ("", None) or r.get("page") in ("", None)]
        if no_page:
            raise ValueError(f"{self.path}: {len(no_page)} rows lack book/page (e.g. {no_page[0]}); the bootstrap "
                             "resamples pages, so rerun run_eval on samples whose meta.json has them")

    def values(self, sample_ids: list[str], mask: str, metric: str) -> np.ndarray | None:
        col = "mse" if metric == "psnr" else metric
        vals = [self.rows[(s, mask)][col] for s in sample_ids]
        if any(v in ("", None) for v in vals):
            return None  # e.g. LPIPS switched off
        return np.array([float(v) for v in vals])

    def record(self) -> dict:
        env = self.summary.get("environment", {})
        maxdiff = max(int(r["pred_outside_maxdiff"]) for r in self.rows.values())
        inp = self.summary.get("inpainter", {})
        return {"path": str(self.path), "run_name": self.name, "inpainter": inp.get("name"),
                "role": inp.get("role"), "sha256": inp.get("sha256"), "caveat": inp.get("caveat"), "n_samples": len(self.samples),
                "device": env.get("device"), "gpu": env.get("gpu"), "git_commit": env.get("git_commit"),
                "max_pred_outside_maxdiff": maxdiff}


def check_compatible(runs: list[Run]) -> None:
    """Refuse runs that aren't paired: other samples, masks, evaluation regions or holes, or hardware.
    Each Run has already checked that its rows cover every sample x mask once."""
    if len(runs) < 2:
        raise ValueError("need at least two runs to compare")
    names = [r.name for r in runs]
    if len(set(names)) != len(names):
        raise ValueError(f"run names must differ: {names}")
    ref = runs[0]
    for r in runs[1:]:
        if r.samples != ref.samples:
            only = sorted(set(r.samples) ^ set(ref.samples))[:5]
            raise ValueError(f"{r.name} and {ref.name} cover different samples (e.g. {only})")
        if r.masks != ref.masks:
            raise ValueError(f"{r.name} and {ref.name} use different inference masks: {r.masks} vs {ref.masks}")
        for (sid, mask), row in r.rows.items():
            other = ref.rows.get((sid, mask))
            if other is None:
                raise ValueError(f"{ref.name} has no row for {sid} [{mask}]")
            for k in ("eval_px", "hole_px", "background", "book", "page"):
                if row.get(k) != other.get(k):
                    raise ValueError(f"{sid} [{mask}]: {k} differs between {r.name} ({row.get(k)}) "
                                     f"and {ref.name} ({other.get(k)}); not the same evaluation")
        a, b = ref.summary.get("eval_region"), r.summary.get("eval_region")
        if a != b:
            raise ValueError(f"evaluation region differs: {ref.name} {a!r}, {r.name} {b!r}")
        for k in ("device", "gpu"):
            a, b = ref.summary["environment"].get(k), r.summary["environment"].get(k)
            if a != b:
                raise ValueError(f"{k} differs: {ref.name} ran on {a!r}, {r.name} on {b!r}. "
                                 "Run every condition on the same hardware (CLAUDE.md, Conventions)")


def _favours(metric: str, lo: float | None, hi: float | None) -> tuple[bool | None, str]:
    if lo is None:
        return None, ""
    if lo <= 0 <= hi:
        return False, ""
    b_higher = lo > 0
    return True, ("a" if b_higher == LOWER_IS_BETTER[metric] else "b")


def _interval(reps: np.ndarray, can_vary: bool) -> tuple[float | None, float | None]:
    """No interval for a group whose replicates can't differ: every background type in it has a
    single page, so every replicate draws the same samples and the width would be a false 0."""
    return interval(reps) if can_vary else (None, None)


def _r(v):
    return "" if v is None else v


def compare(run_paths: list[str | Path], out_dir: str | Path, n_boot: int = 10_000, seed: int = 0,
            overwrite: bool = False) -> dict:
    runs = [Run(p) for p in run_paths]
    check_compatible(runs)
    out_dir = Path(out_dir)
    # Everything that can fail runs before an earlier result is cleared (as in run_eval).
    ref = runs[0]
    sids = ref.samples
    masks = ref.masks
    first = {sid: ref.rows[(sid, masks[0])] for sid in sids}
    backgrounds = [first[s]["background"] for s in sids]
    clusters = [(first[s]["book"], first[s]["page"]) for s in sids]  # the page is the resampling unit
    W = cluster_weights(clusters, backgrounds, n_boot, seed)

    groups = {bg: [i for i, b in enumerate(backgrounds) if b == bg] for bg in sorted(set(backgrounds))}
    groups["all"] = list(range(len(sids)))
    group_info = {g: {"n": len(idx), "n_pages": len({clusters[i] for i in idx})} for g, idx in groups.items()}
    # A group's replicates vary only if some background type in it has two or more pages.
    pages_per_type = {bg: group_info[bg]["n_pages"] for bg in set(backgrounds)}
    can_vary = {g: (max(pages_per_type.values()) if g == "all" else pages_per_type[g]) >= 2 for g in groups}

    # values[(run, mask, metric)] -> per-sample array over all samples (sid order)
    values = {(r.name, m, met): r.values(sids, m, met) for r in runs for m in masks for met in METRICS}

    if out_dir.exists() and any(out_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{out_dir} already holds results; pass --overwrite to replace them")
        if not (out_dir / "config.yaml").is_file():
            raise FileExistsError(f"{out_dir} is not empty and has no config.yaml; refusing to clear it")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {"runs": [str(p) for p in run_paths], "out": str(out_dir), "n_boot": n_boot, "seed": seed,
           "ci_level": 0.95, "unit": "Manga109 page (book, page), resampled within each background type",
           "metrics": list(METRICS), "psnr": "group PSNR from the group's mean MSE",
           "multiple_comparisons": "none"}
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    table, widths = [], {}
    for r in runs:
        for m in masks:
            for g, idx in groups.items():
                for met in METRICS:
                    x = values[(r.name, m, met)]
                    if x is None:
                        continue
                    point, reps = replicates(met, x[idx], W[:, idx])
                    lo, hi = _interval(reps, can_vary[g])
                    table.append({"run": r.name, "inference_mask": m, "background": g, "metric": met,
                                  **group_info[g], "estimate": _r(point), "ci_low": _r(lo), "ci_high": _r(hi)})
                    if lo is not None:
                        widths.setdefault(g, {}).setdefault(met, {"estimate": [], "diff": []})["estimate"].append(hi - lo)

    comps = []

    def add(kind, a_name, b_name, a_key, b_key, run_name, mask_name):
        for g, idx in groups.items():
            for met in METRICS:
                a, b = values[a_key + (met,)], values[b_key + (met,)]
                if a is None or b is None:
                    continue
                pa, _ = replicates(met, a[idx], W[:, idx])
                pb, _ = replicates(met, b[idx], W[:, idx])
                point, reps = diff_replicates(met, a[idx], b[idx], W[:, idx])
                lo, hi = _interval(reps, can_vary[g])
                excl, fav = _favours(met, lo, hi)
                comps.append({"kind": kind, "a": a_name, "b": b_name, "run": run_name, "inference_mask": mask_name,
                              "background": g, "metric": met, "a_estimate": _r(pa), "b_estimate": _r(pb),
                              "diff": _r(point), "ci_low": _r(lo), "ci_high": _r(hi),
                              "excludes_zero": _r(excl), "favours": fav})
                if kind == "run" and lo is not None:
                    widths[g][met]["diff"].append(hi - lo)

    for m in masks:
        for ra, rb in combinations(runs, 2):
            add("run", ra.name, rb.name, (ra.name, m), (rb.name, m), "", m)
    for r in runs:
        for ma, mb in combinations(masks, 2):
            add("mask", ma, mb, (r.name, ma), (r.name, mb), r.name, "")

    for name, rows, fields in (("table.csv", table, TABLE_FIELDS), ("comparisons.csv", comps, COMP_FIELDS)):
        with open(out_dir / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    summary = {
        "runs": [r.record() for r in runs],
        "n_boot": n_boot, "seed": seed, "unit": cfg["unit"],
        "groups": group_info,
        "median_ci_width": {g: {met: {k: (float(np.median(v)) if v else None) for k, v in d.items()}
                                for met, d in ms.items()} for g, ms in widths.items()},
        "median_ci_width_note": "per background and metric: median width of the 95% intervals over run x mask "
                                "('estimate') and over the between-run differences ('diff')",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run_eval folders; differences are later minus earlier")
    ap.add_argument("--out", default="results/inpainting/stage1_synth")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true", help="replace an earlier comparison in --out")
    ap.add_argument("--debug", action="store_true",
                    help="200 replicates into '<out>_debug' (replaced on every debug run)")
    args = ap.parse_args(argv)
    out, n_boot, overwrite = Path(args.out), args.n_boot, args.overwrite
    if args.debug:
        n_boot = min(n_boot, 200)
        if not out.name.endswith("_debug"):
            out = out.with_name(out.name + "_debug")
        overwrite = True
    s = compare(args.runs, out, n_boot=n_boot, seed=args.seed, overwrite=overwrite)
    print(f"{len(s['runs'])} runs, {s['groups']['all']['n']} samples / {s['groups']['all']['n_pages']} pages, "
          f"{n_boot} replicates -> {out}")
    for g, ms in s["median_ci_width"].items():
        print(f"  {g:13s} n={s['groups'][g]['n']:4d}  median 95% CI width: " +
              "  ".join(f"{met} {d['estimate']:.3g}/{d['diff']:.3g}" for met, d in ms.items()
                        if d["estimate"] is not None and d["diff"] is not None) + "  (mean / diff)")


if __name__ == "__main__":
    main()
