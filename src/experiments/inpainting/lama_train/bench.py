"""Exp. 1 stage 2, step 3 (B2): throughput and memory of the training step per precision x micro-batch, on one GPU.

Plan: plans/2026-12-10-stage2-debug-finetune.md (local), B2. Feeds the training-GPU choice (completion time),
AMP's speed half (E1-33: >= 1.3x img/s, or the only way micro-batch 8 fits) and the micro-batch per GPU.

    python -m src.experiments.inpainting.lama_train.bench --config configs/inpainting/train_c3.yaml
    python -m src.experiments.inpainting.lama_train.bench --debug     # tiny G/D, CPU, seconds

- Real release weights (loaded once), the real DataLoader (train split, C3 masks: the costlier sampler, with the
  config's num_workers), and train.train_step itself, so data loading, mask sampling and PNG decoding count.
- Grid: precision {fp32, amp, amp + ResNetPL fp32, amp_bf16 (native bf16 only)} x micro-batch (1, 2, 4, 8, 16),
  grad_accum = max(1, 8 // micro): effective batch 8, except the information-only micro-batch-16 cell at 16.
  Within a precision, micro-batches grow until one runs out of memory.
- Each cell: fresh models from the release state, `warmup` steps, then `steps` timed optimizer steps. A cell runs in
  a helper that keeps no reference to an out-of-memory error; gc + empty_cache + peak reset follow each cell.
- Also times one validation pass on `val_limit` crops (fp32, 3 inference masks), to estimate val cost per check.
- Writes results/inpainting/stage2_bench/<gpu>/{config.yaml,summary.json} (--debug: stage2_bench_debug/).
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import re
import shutil
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from src.experiments.inpainting.lama_train import train as T
from src.experiments.inpainting.lama_train.data import StreamSampler, SynthTrainSet
from src.experiments.inpainting.lama_train.losses import LamaLosses, LossConfig
from src.experiments.inpainting.lama_train.masks import MaskConfig
from src.experiments.inpainting.lama_train.upstream import (REPO, build_discriminator, build_generator,
                                                            build_resnet_pl, fft_in_fp32, load_release)

TARGET_EFFECTIVE = 8
MODES = {  # name -> (precision, resnet_pl_fp32)
    "fp32": ("fp32", False),
    "amp": ("amp", False),
    "amp_pl_fp32": ("amp", True),
    "amp_bf16": ("amp_bf16", False),
}


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _is_oom(e: BaseException) -> bool:
    return isinstance(e, getattr(torch, "OutOfMemoryError", ())) or "out of memory" in str(e).lower()


def _cell(cfg: dict, states: dict, ds: SynthTrainSet, device: str, warmup: int, steps: int) -> dict:
    """One grid cell; returns its measurements. Raises only non-OOM errors (OOM -> status 'oom')."""
    m = cfg["model"]
    torch.manual_seed(cfg["seed"])
    G = build_generator(m["generator"] or None)
    D = build_discriminator(m["discriminator"] or None)
    if states["generator"] is not None:
        G.load_state_dict(states["generator"])
        D.load_state_dict(states["discriminator"])
    pl, _ = build_resnet_pl(cfg["losses"]["resnet_pl_weight"], weights_root=None, release_state=states["resnet_pl"])
    losses = LamaLosses(D, pl, LossConfig(**cfg["losses"]))
    G.to(device)
    losses.to(device)
    if T.PRECISIONS[cfg["precision"]] is not None:
        fft_in_fp32(G)
    o = cfg["optim"]
    opt_g = torch.optim.Adam(G.parameters(), lr=o["lr_g"], betas=tuple(o["betas"]))
    opt_d = torch.optim.Adam(D.parameters(), lr=o["lr_d"], betas=tuple(o["betas"]))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["precision"] == "amp")
    T.train_mode(G, losses, cfg)
    loader = DataLoader(ds, batch_size=o["micro_batch"], sampler=StreamSampler(len(ds), cfg["seed"]),
                        num_workers=cfg["num_workers"], pin_memory=device.startswith("cuda"))
    batches = iter(loader)
    cuda = device.startswith("cuda")
    out = {"status": "ok"}
    try:
        for _ in range(warmup):
            T.train_step(G, losses, opt_g, opt_d, scaler, batches, cfg, device)
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        wait, skips = 0.0, 0
        t0 = time.perf_counter()
        for _ in range(steps):
            r = T.train_step(G, losses, opt_g, opt_d, scaler, batches, cfg, device)
            wait += r["data_wait"]
            skips += r["g_skipped"] or r["d_skipped"]  # steps with any skip, as train.py's guard counts
        if cuda:
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        out.update(s_per_step=dt / steps, img_per_s=steps * o["effective_batch"] / dt, data_wait_share=wait / dt,
                   skips=skips, peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9 if cuda else None)
    except RuntimeError as e:
        if not _is_oom(e):
            raise
        out = {"status": "oom"}
    finally:
        del batches, loader, opt_g, opt_d, scaler, losses, G, D, pl
    return out


def _cleanup(device: str) -> None:
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _val_cost(cfg: dict, states: dict, device: str, val_limit: int, out_dir: Path) -> dict:
    """Seconds for one val pass on `val_limit` crops, scaled to the full val split."""
    from src.data.synth.io import sample_dirs
    from src.eval.image_metrics import LPIPSBox
    vcfg = copy.deepcopy(cfg)
    vcfg["data"]["val_limit"] = val_limit
    vcfg["run_name"] = "bench_val"
    m = vcfg["model"]
    G = build_generator(m["generator"] or None)
    if states["generator"] is not None:
        G.load_state_dict(states["generator"])
    G.to(device)
    mm = vcfg["metrics"]
    lp = LPIPSBox(net=mm["lpips_net"], device=device, pad=mm["lpips_pad_px"], min_size=mm["lpips_min_px"],
                  pretrained=mm["lpips_pretrained"])
    tmp = out_dir / "_val_tmp"
    try:
        T.run_val(G, vcfg, 0, device, lp, tmp, {"name": "bench"})  # warm-up (LPIPS load, cuDNN autotune)
        t0 = time.perf_counter()
        T.run_val(G, vcfg, 1, device, lp, tmp, {"name": "bench"})
        dt = time.perf_counter() - t0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    n_full = len(sample_dirs(T._repo_path(cfg["data"]["val_root"])))
    n = min(val_limit, n_full)
    del G
    return {"crops_timed": n, "seconds": dt, "seconds_per_crop": dt / n, "val_crops": n_full,
            "seconds_per_full_check": dt / n * n_full}


def run(cfg: dict, modes: list[str], micros: list[int], warmup: int, steps: int, out_root: str,
        val_limit: int | None, target: int = TARGET_EFFECTIVE) -> dict:
    from src.pipeline.device import resolve_device
    base = T.resolve_config(cfg)
    device = resolve_device(base["device"])
    cuda = device.startswith("cuda")
    if cuda:
        torch.backends.cudnn.benchmark = True
    gpu = T._gpu_name(device) or "cpu"
    out_dir = REPO / out_root / _slug(gpu)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = base["model"]
    if m["release"]:
        rel = load_release(REPO / m["release"], m["release_sha256"])
        states = {"generator": rel["generator"], "discriminator": rel["discriminator"], "resnet_pl": rel["resnet_pl"],
                  "start_checkpoint_sha256": rel["meta"]["sha256"]}
    else:
        states = {"generator": None, "discriminator": None, "resnet_pl": None, "start_checkpoint_sha256": None}
    ds = SynthTrainSet(REPO / base["data"]["train_root"], "c3", base["seed"], MaskConfig.from_dict(base["masks"]),
                       limit=base["data"]["train_limit"])
    cells = []
    for mode in modes:
        precision, pl_fp32 = MODES[mode]
        if precision == "amp" and not cuda:
            cells.append({"mode": mode, "status": "skipped (needs CUDA)"})
            continue
        if precision == "amp_bf16" and not (cuda and T.native_bf16()):
            cells.append({"mode": mode, "status": "skipped (no native bf16)"})
            continue
        for micro in sorted(set(micros)):  # ascending, so the stop at the first OOM skips only larger ones
            accum = max(1, target // micro)
            c = copy.deepcopy(base)
            c["precision"] = precision
            c["losses"]["resnet_pl_fp32"] = pl_fp32
            c["optim"].update(micro_batch=micro, grad_accum=accum, effective_batch=micro * accum)
            print(f"{mode} micro {micro} x accum {accum} ...", flush=True)
            r = _cell(c, states, ds, device, warmup, steps)
            _cleanup(device)
            cells.append({"mode": mode, "precision": precision, "resnet_pl_fp32": pl_fp32, "micro_batch": micro,
                          "grad_accum": accum, "effective_batch": micro * accum, **r})
            print(f"  -> {json.dumps(cells[-1])}", flush=True)
            if r["status"] == "oom":
                break  # larger micro-batches won't fit either
    best = {}
    for mode in modes:
        ok = [c for c in cells if c.get("mode") == mode and c.get("status") == "ok"
              and c["effective_batch"] == target]
        if ok:
            b = max(ok, key=lambda c: c["img_per_s"])
            best[mode] = {"micro_batch": b["micro_batch"], "grad_accum": b["grad_accum"], "img_per_s": b["img_per_s"],
                          "peak_mem_gb": b["peak_mem_gb"], "largest_micro_that_fits":
                          max(c["micro_batch"] for c in cells if c.get("mode") == mode and c.get("status") == "ok")}
    speedup = {mode: best[mode]["img_per_s"] / best["fp32"]["img_per_s"]
               for mode in best if mode != "fp32" and "fp32" in best}
    val = _val_cost(base, states, device, val_limit, out_dir) if val_limit else None
    summary = {"gpu": gpu, "device": device, "torch": torch.__version__,
               "cuda_capability": list(torch.cuda.get_device_capability()) if cuda else None,
               "start_checkpoint_sha256": states["start_checkpoint_sha256"], "warmup_steps": warmup,
               "timed_steps": steps, "target_effective_batch": target, "num_workers": base["num_workers"],
               "cells": cells, "best_at_target_effective": best, "speedup_vs_fp32": speedup,
               "amp_speed_rule": "E1-33: AMP passes the speed half if >= 1.3x fp32 img/s, or it is the only way "
                                 "micro-batch 8 fits", "val_cost": val, "git_sha": T.git_sha()}
    (out_dir / "config.yaml").write_text(yaml.safe_dump(
        {"modes": modes, "micros": micros, "warmup": warmup, "steps": steps, "val_limit": val_limit,
         "base_config": base}, sort_keys=False))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"gpu": gpu, "best_at_target_effective": best, "speedup_vs_fp32": speedup, "val_cost": val}, indent=2))
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=REPO / "configs" / "inpainting" / "train_c3.yaml")
    ap.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES))
    ap.add_argument("--micros", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--val-limit", type=int, default=20, help="crops for the val-cost estimate (0: skip)")
    ap.add_argument("--num-workers", type=int)
    ap.add_argument("--device")
    ap.add_argument("--out-root", default="results/inpainting/stage2_bench")
    ap.add_argument("--debug", action="store_true",
                    help="tiny G/D, random weights, CPU, effective batch 2, micro 1-2, 1+2 steps")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out_root, micros, warmup, steps, val_limit = args.out_root, args.micros, args.warmup, args.steps, args.val_limit
    target = TARGET_EFFECTIVE
    if args.debug:
        cfg = T.debug_config(cfg)
        out_root, micros, warmup, steps, val_limit, target = "results/inpainting/stage2_bench_debug", [1, 2], 1, 2, 2, 2
    if args.num_workers is not None:
        cfg["num_workers"] = args.num_workers
    if args.device:
        cfg["device"] = args.device
    run(cfg, args.modes, micros, warmup, steps, out_root, val_limit or None, target)


if __name__ == "__main__":
    main()
