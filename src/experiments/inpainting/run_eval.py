"""Score an inpainter on synthetic text-removal samples (Experiment 1).

For every sample and every inference mask (pixel, pixel_dil5, box): inpaint, put the original
pixels back outside the inference mask, and score MAE / PSNR / SSIM / LPIPS inside the sample's
fixed evaluation region E = mask_box ∪ dilate(mask_pixel, 5). See src/eval/image_metrics.py.

Samples use the format in src/data/synth/io.py. Outputs go to results/inpainting/<run_name>/:
    config.yaml       the config as run, with the inpainter record (checkpoint SHA-256 for LaMa)
    per_sample.csv    one row per sample x inference mask
    summary.json      means per background x inference mask, plus device and versions
    outputs/<mask>/<sample_id>.png   inpainted images (gitignored), if save_outputs

Usage:
    python -m src.experiments.inpainting.run_eval --config configs/inpainting/telea.yaml
    python -m src.experiments.inpainting.run_eval --config configs/inpainting/telea.yaml --debug
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.data.synth.io import Sample, iter_samples
from src.eval.image_metrics import LPIPSBox, check_outside, composite, eval_region, score
from src.pipeline.masks import dilate

CSV_FIELDS = ("sample_id", "background", "inference_mask", "eval_px", "hole_px",
              "mae", "psnr", "ssim", "lpips", "seconds")
METRICS = ("mae", "psnr", "ssim", "lpips", "seconds")
_MODE = re.compile(r"^(pixel|box|pixel_dil(\d+))$")


def inference_mask(s: Sample, mode: str) -> np.ndarray:
    """Boolean mask to inpaint: 'pixel', 'pixel_dil<N>', or 'box'."""
    m = _MODE.match(mode)
    if not m:
        raise ValueError(f"inference mask must be pixel, pixel_dil<N> or box, got {mode!r}")
    if mode == "box":
        return s.mask_box.copy()
    px = int(m.group(2) or 0)
    return dilate(s.mask_pixel.astype(np.uint8) * 255, px) > 0


def _git_commit() -> str | None:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def _environment(device: str) -> dict:
    import torch
    env = {"device": device, "platform": platform.platform(), "python": sys.version.split()[0],
           "opencv": cv2.__version__, "numpy": np.__version__, "torch": torch.__version__,
           "git_commit": _git_commit()}
    try:
        from importlib.metadata import version
        env["lpips"] = version("lpips")
    except Exception:
        env["lpips"] = None
    if device.startswith("cuda") and torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
    return env


def summarize(rows: list[dict]) -> dict:
    """Means per background x inference mask, plus 'all' backgrounds. PSNR means skip None (MSE 0)."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["background"], r["inference_mask"])].append(r)
        groups[("all", r["inference_mask"])].append(r)
    out: dict[str, dict] = {}
    for (bg, mode), rs in sorted(groups.items()):
        g = {"n": len(rs)}
        for k in METRICS:
            vals = [r[k] for r in rs if r[k] is not None]
            g[k] = float(np.mean(vals)) if vals else None
        g["psnr_null"] = sum(r["psnr"] is None for r in rs)
        out.setdefault(bg, {})[mode] = g
    return out


def run(cfg: dict, out_dir: str | Path, limit: int | None = None) -> dict:
    """Evaluate the configured inpainter and write the outputs. Returns the summary."""
    from src.pipeline.device import resolve_device
    from src.pipeline.inpaint import build_inpainter

    seed = cfg.get("seed", 0)
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)

    device = resolve_device(cfg.get("device", "auto"))
    m = cfg.get("metrics", {})
    modes = cfg.get("inference_masks", ["pixel", "pixel_dil5", "box"])
    for mode in modes:  # validate names before any work
        if not _MODE.match(mode):
            raise ValueError(f"unknown inference mask {mode!r}")
    region_px = m.get("eval_dilate_px", 5)
    outside_tol = m.get("outside_tol", 0)
    warmup = cfg.get("warmup_runs", 0)

    inpainter, inp_record = build_inpainter(cfg["inpainter"], device)
    lpips_model = LPIPSBox(net=m.get("lpips_net", "alex"), device=device, pad=m.get("lpips_pad_px", 16),
                           min_size=m.get("lpips_min_px", 64), pretrained=m.get("lpips_pretrained", True))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = dict(cfg, resolved_device=device, inpainter_record=inp_record)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(saved, sort_keys=False, allow_unicode=True))
    save_outputs = cfg.get("save_outputs", True)

    rows: list[dict] = []
    warmed: set[tuple[int, int]] = set()
    n_samples = 0
    for s in iter_samples(cfg["data"]["root"], limit if limit is not None else cfg["data"].get("limit")):
        n_samples += 1
        region = eval_region(s.mask_pixel, s.mask_box, region_px)
        check_outside(s.input, s.target, region, outside_tol, what=f"{s.sample_id}: input and target")
        if s.input.shape[:2] not in warmed:  # TorchScript re-optimizes for each new input size
            for _ in range(warmup):
                inpainter.inpaint(s.input, s.mask_box.astype(np.uint8) * 255)
            warmed.add(s.input.shape[:2])
        for mode in modes:
            hole = inference_mask(s, mode)
            if (hole & ~region).any():
                raise ValueError(f"{s.sample_id}: inference mask {mode!r} extends outside the evaluation region")
            t = time.perf_counter()
            pred = inpainter.inpaint(s.input, hole.astype(np.uint8) * 255)
            seconds = time.perf_counter() - t
            out = composite(pred, s.input, hole)
            check_outside(out, s.input, hole, 0, what=f"{s.sample_id} [{mode}]: output and input")
            rows.append({"sample_id": s.sample_id, "background": s.background, "inference_mask": mode,
                         "hole_px": int(hole.sum()), "seconds": seconds,
                         **score(out, s.target, region, lpips_model, m.get("ssim_ring_px", 5))})
            if save_outputs:
                from PIL import Image
                (out_dir / "outputs" / mode).mkdir(parents=True, exist_ok=True)
                Image.fromarray(out).save(out_dir / "outputs" / mode / f"{s.sample_id}.png")

    with open(out_dir / "per_sample.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r[k] is None else r[k]) for k in CSV_FIELDS})

    summary = {
        "run_name": out_dir.name,
        "n_samples": n_samples,
        "inference_masks": modes,
        "eval_region": f"mask_box | dilate(mask_pixel, {region_px})",
        "inpainter": inp_record,
        "seed": seed,
        "environment": _environment(device),
        "results": summarize(rows),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/inpainting/telea.yaml")
    ap.add_argument("--run-name", default=None, help="folder under results/inpainting/ (default: config run_name)")
    ap.add_argument("--data-root", default=None, help="sample folder (overrides data.root)")
    ap.add_argument("--out-dir", default=None, help="write here instead of results/inpainting/<run_name>")
    ap.add_argument("--limit", type=int, default=None, help="first N samples only")
    ap.add_argument("--device", default=None, help="auto | cpu | mps | cuda (overrides the config)")
    ap.add_argument("--debug", action="store_true", help="3 samples on CPU, run name '<run_name>_debug'")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    if args.device:
        cfg["device"] = args.device
    limit = args.limit
    run_name = args.run_name or cfg.get("run_name") or Path(args.config).stem
    if args.debug:
        cfg["device"] = "cpu"
        limit = 3 if limit is None else min(limit, 3)
        run_name = args.run_name or f"{run_name}_debug"
    cfg["run_name"] = run_name
    out_dir = Path(args.out_dir) if args.out_dir else Path("results/inpainting") / run_name

    summary = run(cfg, out_dir, limit)
    allm = summary["results"].get("all", {})
    print(f"{summary['n_samples']} samples, device={summary['environment']['device']} -> {out_dir}")
    for mode, g in allm.items():
        fmt = lambda v: "-" if v is None else f"{v:.4f}"  # noqa: E731
        print(f"  {mode:12s} MAE {fmt(g['mae'])}  PSNR {fmt(g['psnr'])}  SSIM {fmt(g['ssim'])}  LPIPS {fmt(g['lpips'])}")


if __name__ == "__main__":
    main()
