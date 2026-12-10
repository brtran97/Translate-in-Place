"""Exp. 1 stage 2: fine-tune big-lama as C3 (random masks) or C4 (text masks), with exact checkpoint/resume.

Plan: plans/2026-12-10-stage2-debug-finetune.md (local). Decisions: E1-29 to E1-36, I-4 (decision log).

    python -m src.experiments.inpainting.lama_train.train --config configs/inpainting/train_c3.yaml
    python -m src.experiments.inpainting.lama_train.train --config configs/inpainting/train_c3.yaml \\
        --out-root results/inpainting/stage2_tune --run-name c3_lr1e-4 --lr-g 1e-4 --lr-d 1e-5 --max-steps 3000
    python -m src.experiments.inpainting.lama_train.train --debug   # tiny G, CPU, a few steps, *_debug folders

One optimizer step = `grad_accum` micro-batches (effective batch = micro_batch x grad_accum, fixed per run).
Per micro-batch: one G forward (E1-32), G loss against the hybrid reference (E1-31), backward of loss/accum
(GradScaler under fp16 AMP); then D's loss in fp32 on predicted.detach(), backward of loss/accum. Neither
optimizer steps mid-accumulation, so every micro-batch of a step sees the same D. Then: G unscale, clip, step;
D clip, step. D still steps when the GradScaler skips G (its loss is fp32 and finite-checked). Under fp16 AMP a
non-finite D loss or D gradient norm skips D's step; under fp32/bf16 any non-finite loss or gradient norm stops the
run. The skip guard counts steps with any skip (G or D), at most 1% after 100 steps.

Per step: train -> log (if due) -> val (if due) -> checkpoint (if due, stopping, or final).

Checkpoints (ckpt.py): every ckpt_every_min, at step boundaries; the run stops itself stop_margin_min before the
Slurm job's end ($SLURM_JOB_END_TIME, else squeue) or on SIGUSR1, saves and exits 0, so the next task of a
serial job array resumes. Resume refuses a checkpoint whose training settings differ (hash of TRAINING keys);
operational settings (max_steps, val_every, ...) may change. Raising max_steps continues a finished run.
On resume at step S, metrics.csv and val.csv keep only rows <= S and val/step_N for N > S is removed, so a job
killed between checkpoints leaves no duplicate or stale rows.

BatchNorm: bn_g / bn_d "frozen" keeps BN layers in eval mode (running stats fixed, affine weights train), re-applied
after every .train(); "train" uses batch statistics. With bn_d "train", D normalizes each forward by its own batch
(real and fake are separate forwards, as upstream); its running stats update but are never used (D never runs in
eval mode), and R1 differentiates through batch-stat BN, as upstream.

Validation (step 0, every val_every, final): the val split scored exactly like run_eval on the test split:
G in eval mode, fp32, autocast off, through export.InpaintWrapper and LamaInpainter's pre/post-processing
(src.pipeline.inpaint.lama_inpaint), composited, scored in region E. Each check writes val/step_NNNNNNN/ in
run_eval's format (run_name "<run>_step_NNNNNNN") so compare.py can bootstrap any two checks.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from src.data.synth.io import load_sample, sample_dirs
from src.eval.image_metrics import LPIPSBox, check_outside, composite, eval_region, score
from src.experiments.inpainting.lama_train import ckpt as C
from src.experiments.inpainting.lama_train.data import StreamSampler, SynthTrainSet, advance_cursor, check_complete
from src.experiments.inpainting.lama_train.export import (CHECK_SIZES, DEBUG_CHECK_SIZES, DEBUG_GENERATOR, TRACE_SIZE,
                                                          InpaintWrapper, export_generator, git_sha)
from src.experiments.inpainting.lama_train.losses import LamaLosses, LossConfig, generator_input, hybrid_reference
from src.experiments.inpainting.lama_train.masks import MaskConfig
from src.experiments.inpainting.lama_train.upstream import (BIG_LAMA_DISCRIMINATOR, BIG_LAMA_GENERATOR, REPO,
                                                            build_discriminator, build_generator, build_resnet_pl,
                                                            fft_in_fp32, load_release, rel)
from src.experiments.inpainting.run_eval import CSV_FIELDS, _environment, _pred_outside_maxdiff, inference_mask, summarize
from src.pipeline.inpaint import lama_inpaint

PRECISIONS = {"fp32": None, "amp": torch.float16, "amp_bf16": torch.bfloat16}
BN_MODES = ("frozen", "train")
DEBUG_DISCRIMINATOR = dict(input_nc=3, ndf=8, n_layers=2)

# Training settings: hashed, a resume refuses a change. Everything else is operational.
TRAINING_KEYS = ("condition", "seed", "data", "model", "optim", "precision", "bn_g", "bn_d", "losses", "masks")
DATA_TRAINING_KEYS = ("train_root", "train_limit")
OPERATIONAL_KEYS = ("run_name", "max_steps", "ckpt_every_min", "stop_margin_min", "keep_checkpoints", "val_every",
                    "val_masks", "log_every", "num_workers", "device", "out_root", "ckpt_root", "skip_guard",
                    "metrics", "export")
DATA_KEYS = DATA_TRAINING_KEYS + ("val_root", "val_limit")
OPTIM_KEYS = ("effective_batch", "micro_batch", "grad_accum", "lr_g", "lr_d", "betas", "grad_clip")
MODEL_KEYS = ("release", "release_sha256", "resnet_pl_weights_root", "generator", "discriminator")

DEFAULTS = {
    "max_steps": 1000, "ckpt_every_min": 30, "stop_margin_min": 15, "keep_checkpoints": 2, "val_every": 500,
    "val_masks": ["pixel", "pixel_dil5", "box"], "log_every": 10, "num_workers": 6, "device": "auto",
    "out_root": "results/inpainting/stage2", "ckpt_root": "checkpoints/stage2",
    "skip_guard": {"warmup_steps": 100, "max_share": 0.01},
    # run_eval's defaults, so val scores match the test protocol
    "metrics": {"eval_dilate_px": 5, "outside_tol": 0, "pred_outside_tol": 2, "lpips_net": "alex",
                "lpips_pad_px": 16, "lpips_min_px": 64, "lpips_pretrained": True, "ssim_ring_px": 5},
    "export": {"trace_size": list(TRACE_SIZE), "check_sizes": [list(s) for s in CHECK_SIZES]},
    "precision": "fp32", "bn_g": "frozen", "bn_d": "train",  # ResNetPL precision: losses.resnet_pl_fp32
}

METRIC_FIELDS = ("step", "epoch", "position", "images", "elapsed_s", "img_per_s", "data_wait_share", "lr_g", "lr_d",
                 "scale", "g_skips", "d_skips", "gen_total", "gen_l1", "gen_adv", "gen_fm", "gen_resnet_pl",
                 "discr_adv", "discr_r1", "discr_real_out", "discr_fake_out", "discr_fake_hole_out",
                 "empty_hole_grid", "grad_norm_g", "grad_norm_d", "peak_mem_gb")
VAL_FIELDS = ("step", "background", "inference_mask", "n", "mae", "mse", "psnr", "ssim", "lpips", "n_exact")


class NonFiniteLoss(RuntimeError):
    pass


def native_bf16() -> bool:
    """Native bf16 (A100/H200, compute capability >= 8). torch.cuda.is_bf16_supported() also counts slow emulation."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


# ------------------------------------------------------------------ config

def resolve_config(cfg: dict) -> dict:
    """Defaults filled in, keys validated, losses/masks normalized (so the hash doesn't depend on YAML spelling)."""
    cfg = copy.deepcopy(cfg)
    unknown = set(cfg) - set(TRAINING_KEYS) - set(OPERATIONAL_KEYS)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)} (training: {TRAINING_KEYS}; operational: {OPERATIONAL_KEYS})")
    for k, v in DEFAULTS.items():
        if isinstance(v, dict):
            cfg[k] = {**copy.deepcopy(v), **(cfg.get(k) or {})}
        else:
            cfg.setdefault(k, copy.deepcopy(v))
    for name, keys in (("data", DATA_KEYS), ("optim", OPTIM_KEYS), ("model", MODEL_KEYS)):
        sub = cfg.get(name) or {}
        bad = set(sub) - set(keys)
        if bad:
            raise ValueError(f"unknown {name} keys: {sorted(bad)}")
        cfg[name] = sub
    for k in ("condition", "seed", "run_name"):
        if k not in cfg:
            raise ValueError(f"config needs {k!r}")
    if cfg["condition"] not in ("c3", "c4"):
        raise ValueError(f"condition must be c3 or c4, got {cfg['condition']!r}")
    if cfg["precision"] not in PRECISIONS:
        raise ValueError(f"precision must be one of {list(PRECISIONS)}, got {cfg['precision']!r}")
    for k in ("bn_g", "bn_d"):
        if cfg[k] not in BN_MODES:
            raise ValueError(f"{k} must be one of {BN_MODES}, got {cfg[k]!r}")
    o = cfg["optim"]
    o.setdefault("betas", [0.9, 0.999])  # torch's Adam defaults; upstream sets only lr
    o.setdefault("grad_clip", 1.0)       # upstream gradient_clip_val 1 (norm)
    for k in ("effective_batch", "micro_batch", "grad_accum", "lr_g", "lr_d"):
        if k not in o:
            raise ValueError(f"optim needs {k!r}")
    if o["micro_batch"] * o["grad_accum"] != o["effective_batch"]:
        raise ValueError(f"micro_batch x grad_accum = {o['micro_batch']} x {o['grad_accum']} != effective_batch "
                         f"{o['effective_batch']} (decision: the effective batch is fixed; change micro x accum)")
    for k in ("train_root", "val_root"):
        if not cfg["data"].get(k):
            raise ValueError(f"data needs {k!r}")
    for k, v in (("micro_batch", o["micro_batch"]), ("grad_accum", o["grad_accum"]),
                 ("effective_batch", o["effective_batch"]), ("keep_checkpoints", cfg["keep_checkpoints"]),
                 ("val_every", cfg["val_every"]), ("log_every", cfg["log_every"]), ("max_steps", cfg["max_steps"])):
        if not (isinstance(v, int) and not isinstance(v, bool) and v >= 1):
            raise ValueError(f"{k} must be an integer >= 1, got {v!r}")
    cfg["data"].setdefault("train_limit", None)
    cfg["data"].setdefault("val_limit", None)
    cfg["losses"] = LossConfig(**(cfg.get("losses") or {})).to_dict()
    cfg["masks"] = {k: list(v) if isinstance(v, tuple) else v
                    for k, v in MaskConfig.from_dict(cfg.get("masks")).to_dict().items()}
    for k in ("generator", "discriminator", "release", "release_sha256", "resnet_pl_weights_root"):
        cfg["model"].setdefault(k, None)
    return cfg


def _repo_path(p) -> Path:
    """A config path: relative paths are relative to the repo, whatever the working directory."""
    return Path(p) if Path(p).is_absolute() else REPO / p


def export_weights_path(ckpt_root, run_name: str) -> Path:
    """Where a finished run's TorchScript export goes; configs/inpainting/c3.yaml / c4.yaml point here."""
    return _repo_path(ckpt_root) / run_name / "export" / f"{run_name}.pt"


def training_settings(cfg: dict) -> dict:
    out = {k: cfg[k] for k in TRAINING_KEYS if k != "data"}
    out["data"] = {k: cfg["data"].get(k) for k in DATA_TRAINING_KEYS}
    return out


def apply_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    cfg = copy.deepcopy(cfg)
    simple = {"run_name": "run_name", "out_root": "out_root", "ckpt_root": "ckpt_root", "precision": "precision",
              "bn_g": "bn_g", "bn_d": "bn_d", "max_steps": "max_steps", "seed": "seed", "val_every": "val_every",
              "stop_margin_min": "stop_margin_min", "ckpt_every_min": "ckpt_every_min", "device": "device",
              "num_workers": "num_workers", "log_every": "log_every"}
    for arg, key in simple.items():
        v = getattr(args, arg, None)
        if v is not None:
            cfg[key] = v
    for arg in ("lr_g", "lr_d", "micro_batch", "grad_accum"):
        v = getattr(args, arg, None)
        if v is not None:
            cfg.setdefault("optim", {})[arg] = v
    if args.gp_coef is not None:
        cfg.setdefault("losses", {})["gp_coef"] = args.gp_coef
    if args.resnet_pl_fp32 is not None:
        cfg.setdefault("losses", {})["resnet_pl_fp32"] = args.resnet_pl_fp32
    if args.val_limit is not None:
        cfg.setdefault("data", {})["val_limit"] = args.val_limit
    return cfg


def debug_config(cfg: dict) -> dict:
    """Tiny G and D, random weights, the *_debug splits, CPU, a few steps, folders that --debug may clear."""
    cfg = copy.deepcopy(cfg)
    cfg["run_name"] = f"{cfg['run_name']}_debug"
    cfg["out_root"] = "results/inpainting/stage2_debug"
    cfg["ckpt_root"] = "checkpoints/stage2_debug"
    cfg["model"] = {"release": None, "release_sha256": None, "resnet_pl_weights_root": None,
                    "generator": DEBUG_GENERATOR, "discriminator": DEBUG_DISCRIMINATOR}
    cfg["data"] = {**cfg.get("data", {}), "train_root": "data/synth/train_debug", "val_root": "data/synth/val_debug",
                   "val_limit": 3}
    cfg["optim"] = {**cfg.get("optim", {}), "effective_batch": 2, "micro_batch": 1, "grad_accum": 2}
    cfg.update(max_steps=3, val_every=2, log_every=1, num_workers=0, device="cpu", precision="fp32")
    cfg["metrics"] = {**cfg.get("metrics", {}), "lpips_pretrained": False}
    cfg["export"] = {"trace_size": list(DEBUG_CHECK_SIZES[0]), "check_sizes": [list(s) for s in DEBUG_CHECK_SIZES]}
    return cfg


# ------------------------------------------------------------------ models

def set_bn_mode(module: nn.Module, mode: str) -> None:
    """"frozen": every BatchNorm in eval mode (running stats fixed; affine weights still train). "train": as the parent."""
    if mode == "frozen":
        for m in module.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()


def train_mode(G: nn.Module, losses: LamaLosses, cfg: dict) -> None:
    G.train()
    losses.train()  # ResNetPL stays in eval (FrozenResNetPL, E1-34)
    set_bn_mode(G, cfg["bn_g"])
    set_bn_mode(losses.discriminator, cfg["bn_d"])


def build_models(cfg: dict, device: str) -> tuple[nn.Module, LamaLosses, dict]:
    m = cfg["model"]
    gen_kwargs = m["generator"] or BIG_LAMA_GENERATOR
    disc_kwargs = m["discriminator"] or BIG_LAMA_DISCRIMINATOR
    torch.manual_seed(cfg["seed"])
    G = build_generator(gen_kwargs)
    D = build_discriminator(disc_kwargs)
    loss_cfg = LossConfig(**cfg["losses"])
    info = {"generator_kwargs": gen_kwargs, "discriminator_kwargs": disc_kwargs}
    if m["release"]:
        release = load_release(REPO / m["release"] if not Path(m["release"]).is_absolute() else m["release"],
                               m["release_sha256"])
        G.load_state_dict(release["generator"], strict=True)
        D.load_state_dict(release["discriminator"], strict=True)
        root = m["resnet_pl_weights_root"]
        pl, pl_report = build_resnet_pl(loss_cfg.resnet_pl_weight,
                                        (REPO / root) if root and not Path(root).is_absolute() else root,
                                        release_state=release["resnet_pl"])
        info.update(start_checkpoint_sha256=release["meta"]["sha256"], release_meta=release["meta"])
    else:
        pl, pl_report = build_resnet_pl(loss_cfg.resnet_pl_weight, weights_root=None)
        info.update(start_checkpoint_sha256=None, release_meta=None)
    info["resnet_pl"] = pl_report
    losses = LamaLosses(D, pl, loss_cfg)
    G.to(device)
    losses.to(device)
    info["fft_units_fp32"] = fft_in_fp32(G) if PRECISIONS[cfg["precision"]] is not None else 0
    return G, losses, info


# ------------------------------------------------------------------ stopping

def job_end_time() -> float | None:
    """The Slurm job's end as a Unix time: $SLURM_JOB_END_TIME, else squeue's %e; None outside Slurm."""
    v = os.environ.get("SLURM_JOB_END_TIME")
    if v and v.strip().isdigit():
        return float(v)
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        return None
    try:
        out = subprocess.run(["squeue", "-h", "-j", job, "-o", "%e"], capture_output=True, text=True,
                             timeout=30).stdout.strip()
        return time.mktime(time.strptime(out, "%Y-%m-%dT%H:%M:%S"))
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


class Stopper:
    """Self-timed stop (margin before the job's end) and a SIGUSR1 backup (sbatch --signal=B:USR1@600)."""

    def __init__(self, margin_min: float):
        self.margin_s = margin_min * 60
        self.end = job_end_time()
        self.flag = False
        self.reason = ""
        self._old = None
        if hasattr(signal, "SIGUSR1"):
            self._old = signal.signal(signal.SIGUSR1, self._on_signal)

    def _on_signal(self, signum, frame):
        self.flag = True
        self.reason = "SIGUSR1"

    def due(self) -> bool:
        if self.flag:
            return True
        if self.end is not None and time.time() >= self.end - self.margin_s:
            self.reason = "job end time"
            return True
        return False

    def close(self) -> None:
        if self._old is not None:
            signal.signal(signal.SIGUSR1, self._old)


# ------------------------------------------------------------------ logs

def _append_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    new = not path.is_file()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})


def _complete_row(r: dict, max_step: int) -> bool:
    """A whole row (a line cut off by a kill has missing fields, None here) at a step <= max_step."""
    if None in r or any(v is None for v in r.values()):
        return False
    try:
        return int(r["step"]) <= max_step
    except (TypeError, ValueError):
        return False


def truncate_logs(out_dir: Path, max_step: int) -> None:
    """Resume at max_step: drop log rows and val folders from after it (a job killed between checkpoints)."""
    for name in ("metrics.csv", "val.csv"):
        p = out_dir / name
        if not p.is_file():
            continue
        with open(p, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames
            rows = [r for r in reader if _complete_row(r, max_step)] if fields else []
        if not fields:  # empty file (killed before the header was written): the next append rewrites it
            p.unlink()
            continue
        tmp = p.with_name(name + ".part")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, p)
    val_dir = out_dir / "val"
    if val_dir.is_dir():
        for p in val_dir.iterdir():
            if p.is_dir() and p.name.startswith("step_") and int(p.name[5:]) > max_step:
                shutil.rmtree(p)


def _event(out_dir: Path, event: str, **kw) -> None:
    rec = {"event": event, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "host": socket.gethostname(),
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
           **kw}
    with open(out_dir / "run_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def _gpu_name(device: str) -> str | None:
    return torch.cuda.get_device_name(0) if device.startswith("cuda") and torch.cuda.is_available() else None


# ------------------------------------------------------------------ validation

def run_val(G: nn.Module, cfg: dict, step: int, device: str, lpips_model: LPIPSBox, out_dir: Path,
            provenance: dict) -> dict:
    """Score the val split like run_eval; write val/step_NNNNNNN/ and val.csv rows. Restores train mode after."""
    m = cfg["metrics"]
    modes = cfg["val_masks"]
    region_px = m["eval_dilate_px"]
    root = _repo_path(cfg["data"]["val_root"])
    check_complete(root)
    dirs = sample_dirs(root, cfg["data"].get("val_limit"))
    vdir = out_dir / "val" / f"step_{step:07d}"
    if vdir.exists():
        shutil.rmtree(vdir)
    vdir.mkdir(parents=True)
    wrapper = InpaintWrapper(G)
    rows: list[dict] = []
    G.eval()
    try:
        with torch.autocast(device_type=device.split(":")[0], enabled=False), \
                open(vdir / "per_sample.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for d in dirs:
                s = load_sample(d)
                region = eval_region(s.mask_pixel, s.mask_box, region_px)
                check_outside(s.input, s.target, region, m["outside_tol"], what=f"{s.sample_id}: input and target")
                for mode in modes:
                    hole = inference_mask(s, mode)
                    if (hole & ~region).any():
                        raise ValueError(f"{s.sample_id}: inference mask {mode!r} extends outside the evaluation region")
                    t = time.perf_counter()
                    pred = lama_inpaint(wrapper, s.input, hole.astype(np.uint8) * 255, device)
                    seconds = time.perf_counter() - t
                    maxdiff = _pred_outside_maxdiff(pred, s.input, hole)
                    if maxdiff > m["pred_outside_tol"]:
                        raise ValueError(f"{s.sample_id} [{mode}]: changed pixels outside the hole (max {maxdiff})")
                    out = composite(pred, s.input, hole)
                    row = {"sample_id": s.sample_id, "book": s.meta.get("book"), "page": s.meta.get("page"),
                           "background": s.background, "inference_mask": mode, "hole_px": int(hole.sum()),
                           "pred_outside_maxdiff": maxdiff, "seconds": seconds,
                           **score(out, s.target, region, lpips_model, m["ssim_ring_px"])}
                    rows.append(row)
                    writer.writerow({k: ("" if row[k] is None else row[k]) for k in CSV_FIELDS})
    finally:
        G.train()
        set_bn_mode(G, cfg["bn_g"])
    run_name = f"{cfg['run_name']}_step_{step:07d}"
    results = summarize(rows)
    (vdir / "config.yaml").write_text(yaml.safe_dump(
        {"run_name": run_name, "step": step, "data": {"root": rel(root), "limit": cfg["data"].get("val_limit")},
         "inference_masks": modes, "metrics": m, "inpainter": provenance}, sort_keys=False))
    summary = {"run_name": run_name, "out_dir": rel(vdir), "step": step, "n_samples": len(dirs),
               "inference_masks": modes, "eval_region": f"mask_box | dilate(mask_pixel, {region_px})",
               "psnr": "group PSNR from the group's mean MSE; n_exact counts samples with MSE 0",
               "inpainter": provenance, "seed": cfg["seed"], "environment": _environment(device), "results": results}
    (vdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _append_csv(out_dir / "val.csv", VAL_FIELDS,
                [{"step": step, "background": bg, "inference_mask": mode, **g}
                 for bg, by_mode in results.items() for mode, g in by_mode.items()])
    return summary


# ------------------------------------------------------------------ one optimizer step

def train_step(G, losses: LamaLosses, opt_g, opt_d, scaler, batches, cfg: dict, device: str) -> dict:
    """One optimizer step over `grad_accum` micro-batches (an iterator). Returns the step's metrics."""
    o = cfg["optim"]
    accum, clip = o["grad_accum"], o["grad_clip"]
    dtype = PRECISIONS[cfg["precision"]]
    dev_type = device.split(":")[0]
    opt_g.zero_grad(set_to_none=True)
    opt_d.zero_grad(set_to_none=True)
    sums: dict[str, float] = defaultdict(float)
    hole_vals: list[float] = []
    empty = 0
    data_wait = 0.0
    d_ok = True
    for _ in range(accum):
        t = time.perf_counter()
        batch = next(batches)
        data_wait += time.perf_counter() - t
        inp, target, mask = (batch[k].to(device, non_blocking=True) for k in ("input", "target", "mask"))
        with torch.autocast(device_type=dev_type, dtype=dtype or torch.float32, enabled=dtype is not None):
            predicted = G(generator_input(inp, mask))
            ref = hybrid_reference(inp, target, mask)
            g_loss, g_m = losses.generator_loss(predicted, ref, mask)
        if not scaler.is_enabled() and not torch.isfinite(g_loss):
            raise NonFiniteLoss(f"non-finite G loss {g_m}")
        scaler.scale(g_loss / accum).backward()
        d_loss, d_m = losses.discriminator_loss(predicted, ref, mask)
        if not torch.isfinite(d_loss):
            if not scaler.is_enabled():
                raise NonFiniteLoss(f"non-finite D loss {d_m}")
            d_ok = False
        else:
            (d_loss / accum).backward()
        sums["gen_total"] += g_loss.item() / accum
        for k, v in {**g_m, **d_m}.items():
            if k == "discr_fake_hole_out":
                if not math.isnan(v):
                    hole_vals.append(v)
            elif k == "empty_hole_grid":
                empty += v
            else:
                sums[k] += v / accum
    # A finite loss can still give non-finite gradients (R1 differentiates twice; FFT overflow). Clipping a
    # non-finite norm writes NaN into the gradients and Adam into the weights, so check the norm before stepping.
    scaler.unscale_(opt_g)
    gn_g = torch.nn.utils.clip_grad_norm_(G.parameters(), clip).item()
    if not scaler.is_enabled() and not math.isfinite(gn_g):
        raise NonFiniteLoss(f"non-finite G gradient norm {gn_g} (finite loss)")
    old_scale = scaler.get_scale()
    scaler.step(opt_g)  # under AMP the scaler skips the step itself when G's gradients are non-finite
    scaler.update()
    g_skipped = scaler.is_enabled() and scaler.get_scale() < old_scale
    if g_skipped:
        gn_g = float("nan")  # the skipped step's norm is inf/NaN; don't let it into the log window
    gn_d = float("nan")
    if d_ok:
        gn_d = torch.nn.utils.clip_grad_norm_(losses.discriminator.parameters(), clip).item()
        if math.isfinite(gn_d):
            opt_d.step()
        elif scaler.is_enabled():
            d_ok, gn_d = False, float("nan")  # AMP: skip D's step, as for a non-finite D loss
        else:
            raise NonFiniteLoss(f"non-finite D gradient norm {gn_d} (finite loss)")
    return {**sums, "discr_fake_hole_out": float(np.mean(hole_vals)) if hole_vals else float("nan"),
            "empty_hole_grid": empty, "grad_norm_g": gn_g, "grad_norm_d": gn_d, "data_wait": data_wait,
            "g_skipped": bool(g_skipped), "d_skipped": not d_ok, "scale": scaler.get_scale()}


# ------------------------------------------------------------------ run

def _ever_checkpointed(out_dir: Path) -> bool:
    """True if the run's log shows a checkpoint, stop or finish, or it has an export."""
    if (out_dir / "export.json").is_file():
        return True
    log = out_dir / "run_log.jsonl"
    if not log.is_file():
        return False
    for line in log.read_text(encoding="utf-8").splitlines():
        try:
            if json.loads(line).get("event") in ("checkpoint", "stop", "done"):
                return True
        except json.JSONDecodeError:
            continue
    return False


def _prepare_dirs(cfg: dict, out_dir: Path, ckpt_dir: Path, overwrite: bool, settings_hash: str):
    """Returns (checkpoint state or None, its path). Clears a fresh run's leftovers only when safe."""
    found = C.latest(ckpt_dir)
    if found is not None:
        state, path = found
        if state["settings_hash"] != settings_hash:
            raise ValueError(f"{path}: its training settings differ from this config's (hash {state['settings_hash'][:12]} "
                             f"vs {settings_hash[:12]}). Use another --run-name, or the same training settings.")
        return state, path
    if C.read_done(ckpt_dir) is not None:
        raise RuntimeError(f"{ckpt_dir} has a DONE marker but no checkpoint; refusing to guess")
    if out_dir.exists() and any(out_dir.iterdir()):
        cfg_path = out_dir / "config.yaml"
        same = False
        if cfg_path.is_file():
            old = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            same = old.get("settings_hash") == settings_hash
        if not (same or overwrite):
            raise FileExistsError(f"{out_dir} holds results but {ckpt_dir} has no checkpoint; pass --overwrite to "
                                  "replace them")
        if not cfg_path.is_file():
            raise FileExistsError(f"{out_dir} is not empty and has no config.yaml; refusing to clear it")
        if same and not overwrite and _ever_checkpointed(out_dir):
            # The checkpoints existed and are gone (deleted to free space after export, or a purge): never wipe a
            # run's results automatically then.
            raise FileExistsError(f"{out_dir} belongs to a run that wrote checkpoints or finished, but {ckpt_dir} has "
                                  "none now; pass --overwrite to start it over, or use another --run-name")
        shutil.rmtree(out_dir)  # a run that died before its first checkpoint, or --overwrite
    return None, None


def run(cfg: dict, overwrite: bool = False, stop_check: Callable[[int], bool] | None = None) -> dict:
    """Train (or resume) one run. Returns {"status": "done"|"stopped", "step": ..., ...}.

    stop_check(step) -> bool is a test hook: True stops the run at that step boundary like the Slurm stop."""
    from src.pipeline.device import resolve_device
    cfg = resolve_config(cfg)
    device = resolve_device(cfg["device"])
    dtype = PRECISIONS[cfg["precision"]]
    if cfg["precision"] == "amp" and not device.startswith("cuda"):
        raise ValueError("precision 'amp' (fp16 + GradScaler) needs CUDA")
    if cfg["precision"] == "amp_bf16" and device.startswith("cuda") and not native_bf16():
        raise ValueError("precision 'amp_bf16' needs a GPU with native bf16 (compute capability >= 8: A100/H200)")
    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    settings = training_settings(cfg)
    shash = C.settings_hash(settings)
    run_name = cfg["run_name"]
    out_dir = _repo_path(cfg["out_root"]) / run_name
    ckpt_dir = _repo_path(cfg["ckpt_root"]) / run_name
    max_steps = int(cfg["max_steps"])

    done = C.read_done(ckpt_dir)
    if done is not None and done >= max_steps:
        print(f"{run_name}: DONE at step {done} >= max_steps {max_steps}; nothing to do")
        return {"status": "done", "step": done, "out_dir": str(out_dir), "ckpt_dir": str(ckpt_dir)}

    state, state_path = _prepare_dirs(cfg, out_dir, ckpt_dir, overwrite, shash)
    out_dir.mkdir(parents=True, exist_ok=True)
    G, losses, info = build_models(cfg, device)
    D = losses.discriminator
    o = cfg["optim"]
    opt_g = torch.optim.Adam(G.parameters(), lr=o["lr_g"], betas=tuple(o["betas"]))
    opt_d = torch.optim.Adam(D.parameters(), lr=o["lr_d"], betas=tuple(o["betas"]))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["precision"] == "amp")
    ds = SynthTrainSet(_repo_path(cfg["data"]["train_root"]), cfg["condition"], cfg["seed"],
                       MaskConfig.from_dict(cfg["masks"]), limit=cfg["data"]["train_limit"])
    n = len(ds)
    step, cursor, skips = 0, (0, 0), {"g": 0, "d": 0, "steps": 0}
    start_sha = info["start_checkpoint_sha256"]
    gpu = _gpu_name(device)
    if state is not None:
        G.load_state_dict(state["generator"])
        D.load_state_dict(state["discriminator"])
        opt_g.load_state_dict(state["opt_g"])
        opt_d.load_state_dict(state["opt_d"])
        scaler.load_state_dict(state["scaler"])
        C.set_rng_state(state["rng"])
        step, cursor, skips = int(state["step"]), tuple(state["cursor"]), dict(state["skips"])
        if state.get("gpu") != gpu:
            print(f"warning: checkpoint was written on {state.get('gpu')!r}, resuming on {gpu!r}")
        if done is not None:
            C.clear_done(ckpt_dir)  # max_steps was raised: continue a finished run
        truncate_logs(out_dir, step)
    saved_cfg = {**cfg, "settings_hash": shash, "resolved_device": device, "gpu": gpu,
                 "start_checkpoint_sha256": start_sha, "generator_kwargs": info["generator_kwargs"],
                 "discriminator_kwargs": info["discriminator_kwargs"], "resnet_pl": info["resnet_pl"],
                 "fft_units_fp32": info["fft_units_fp32"], "train_samples": n}
    (out_dir / "config.yaml").write_text(yaml.safe_dump(saved_cfg, sort_keys=False, allow_unicode=True))
    _event(out_dir, "resume" if state is not None else "start", step=step, cursor=list(cursor), gpu=gpu,
           git_sha=git_sha(), torch=str(torch.__version__), checkpoint=rel(state_path) if state_path else None,
           max_steps=max_steps)
    print(f"{run_name}: {'resume' if state is not None else 'start'} at step {step} (cursor {cursor}) on {device} "
          f"{gpu or ''} | {cfg['condition']} | {cfg['precision']} | micro {o['micro_batch']} x accum {o['grad_accum']} | "
          f"{n} train samples")

    lpips_model = LPIPSBox(net=cfg["metrics"]["lpips_net"], device=device, pad=cfg["metrics"]["lpips_pad_px"],
                           min_size=cfg["metrics"]["lpips_min_px"], pretrained=cfg["metrics"]["lpips_pretrained"])
    provenance = {"name": "lama_train", "role": "stage 2 validation", "run": run_name, "condition": cfg["condition"],
                  "start_checkpoint_sha256": start_sha, "settings_hash": shash}

    def checkpoint(final: bool = False) -> Path:
        st = {"step": step, "cursor": list(cursor), "skips": skips, "generator": G.state_dict(),
              "discriminator": D.state_dict(), "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(),
              "scaler": scaler.state_dict(), "rng": C.rng_state(), "config": saved_cfg, "settings_hash": shash,
              "git_sha": git_sha(), "start_checkpoint_sha256": start_sha, "gpu": gpu, "torch": str(torch.__version__)}
        path = C.save(st, ckpt_dir, step, keep=cfg["keep_checkpoints"], final=final)
        _event(out_dir, "checkpoint", step=step, file=path.name)
        return path

    train_mode(G, losses, cfg)
    if state is None and step < max_steps:
        run_val(G, cfg, 0, device, lpips_model, out_dir, {**provenance, "step": 0})

    stopper = Stopper(cfg["stop_margin_min"])
    loader = DataLoader(ds, batch_size=o["micro_batch"], sampler=StreamSampler(n, cfg["seed"], start=cursor),
                        num_workers=cfg["num_workers"], pin_memory=device.startswith("cuda"))
    batches = iter(loader)
    last_save = time.time()
    window: dict[str, float] = defaultdict(float)
    w_steps, w_time = 0, 0.0
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    status = "done"
    t_run = time.time()
    try:
        while step < max_steps:
            t0 = time.perf_counter()
            m = train_step(G, losses, opt_g, opt_d, scaler, batches, cfg, device)
            dt = time.perf_counter() - t0
            step += 1
            cursor = advance_cursor(cursor[0], cursor[1], o["effective_batch"], n)
            skips["g"] += m["g_skipped"]
            skips["d"] += m["d_skipped"]
            skips["steps"] += m["g_skipped"] or m["d_skipped"]
            w_steps += 1
            w_time += dt
            for k, v in m.items():
                if k in ("g_skipped", "d_skipped", "scale"):
                    continue
                if not math.isfinite(v):  # e.g. a skipped AMP step's loss terms; counted in g_skips/d_skips
                    continue
                window[k] += v
                window[f"_n_{k}"] += 1
            stopping = step < max_steps and (stopper.due() or (stop_check is not None and stop_check(step)))
            if step % cfg["log_every"] == 0 or step == max_steps or stopping:
                row = {k: window[k] / window[f"_n_{k}"] for k in list(window) if not k.startswith("_n_")
                       and k not in ("data_wait", "empty_hole_grid")}
                row.update(step=step, epoch=cursor[0], position=cursor[1], images=step * o["effective_batch"],
                           elapsed_s=round(time.time() - t_run, 1), img_per_s=w_steps * o["effective_batch"] / w_time,
                           data_wait_share=window["data_wait"] / w_time, lr_g=o["lr_g"], lr_d=o["lr_d"],
                           scale=m["scale"], g_skips=skips["g"], d_skips=skips["d"],
                           empty_hole_grid=int(window["empty_hole_grid"]),
                           peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9 if device.startswith("cuda") else None)
                _append_csv(out_dir / "metrics.csv", METRIC_FIELDS, [row])
                print(f"step {step} | ep {cursor[0]} | G {row.get('gen_total', float('nan')):.4f} "
                      f"(l1 {row.get('gen_l1', float('nan')):.4f} pl {row.get('gen_resnet_pl', float('nan')):.4f}) | "
                      f"D {row.get('discr_adv', float('nan')):.4f} (r1 {row.get('discr_r1', float('nan')):.4f}) | "
                      f"real {row.get('discr_real_out', float('nan')):+.3f} hole {row.get('discr_fake_hole_out', float('nan')):+.3f} | "
                      f"{row['img_per_s']:.2f} img/s | skips {skips['g']}/{skips['d']}", flush=True)
                window.clear()
                w_steps, w_time = 0, 0.0
                if device.startswith("cuda"):
                    torch.cuda.reset_peak_memory_stats()
            if step % cfg["val_every"] == 0 or step == max_steps:
                run_val(G, cfg, step, device, lpips_model, out_dir, {**provenance, "step": step})
            g = cfg["skip_guard"]
            if step >= g["warmup_steps"] and skips["steps"] / step > g["max_share"]:
                raise RuntimeError(f"steps with a skip ({skips}) exceed {g['max_share']:.0%} of {step} steps")
            if step == max_steps:
                checkpoint(final=True)
                break
            if stopping or time.time() - last_save >= cfg["ckpt_every_min"] * 60:
                checkpoint()
                last_save = time.time()
            if stopping:
                status = "stopped"
                _event(out_dir, "stop", step=step, reason=stopper.reason or "stop_check")
                print(f"{run_name}: stopped at step {step} ({stopper.reason or 'stop_check'}); checkpoint saved")
                break
    finally:
        stopper.close()
        del batches

    result = {"status": status, "step": step, "out_dir": str(out_dir), "ckpt_dir": str(ckpt_dir)}
    if status == "done":
        exp = cfg["export"]
        sidecar = export_generator(
            {k: v.detach().cpu() for k, v in G.state_dict().items()}, export_weights_path(cfg["ckpt_root"], run_name),
            generator_kwargs=info["generator_kwargs"],
            source={"kind": "run", "run": run_name, "condition": cfg["condition"], "step": step,
                    "start_checkpoint_sha256": start_sha, "settings_hash": shash},
            trace_size=tuple(exp["trace_size"]), check_sizes=tuple(tuple(s) for s in exp["check_sizes"]))
        (out_dir / "export.json").write_text(json.dumps(sidecar, indent=2) + "\n")
        C.write_done(ckpt_dir, step)
        _event(out_dir, "done", step=step, export_sha256=sidecar["sha256"])
        result["export"] = sidecar
        print(f"{run_name}: done at step {step}; exported {sidecar['weights']} (sha256 {sidecar['sha256'][:12]}…)")
    return result


# ------------------------------------------------------------------ CLI

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=REPO / "configs" / "inpainting" / "train_c3.yaml")
    ap.add_argument("--debug", action="store_true", help="tiny G/D, random weights, *_debug splits, CPU, 3 steps; "
                    "clears its own *_debug folders first")
    ap.add_argument("--overwrite", action="store_true", help="replace results of a run that has no checkpoint")
    ap.add_argument("--run-name")
    ap.add_argument("--out-root", help="results parent folder (default results/inpainting/stage2)")
    ap.add_argument("--ckpt-root", help="checkpoint parent folder (default checkpoints/stage2)")
    ap.add_argument("--precision", choices=list(PRECISIONS))
    ap.add_argument("--bn-g", choices=BN_MODES)
    ap.add_argument("--bn-d", choices=BN_MODES)
    ap.add_argument("--lr-g", type=float)
    ap.add_argument("--lr-d", type=float)
    ap.add_argument("--micro-batch", type=int)
    ap.add_argument("--grad-accum", type=int)
    ap.add_argument("--gp-coef", type=float)
    ap.add_argument("--resnet-pl-fp32", action=argparse.BooleanOptionalAction, default=None,
                    help="under AMP, run ResNetPL in fp32 (losses.resnet_pl_fp32)")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--val-every", type=int)
    ap.add_argument("--val-limit", type=int)
    ap.add_argument("--stop-margin-min", type=float)
    ap.add_argument("--ckpt-every-min", type=float)
    ap.add_argument("--log-every", type=int)
    ap.add_argument("--num-workers", type=int)
    ap.add_argument("--device")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.debug:
        cfg = debug_config(cfg)
    cfg = apply_overrides(cfg, args)
    if args.debug:
        rc = resolve_config(cfg)
        for root in (rc["out_root"], rc["ckpt_root"]):
            d = REPO / root / rc["run_name"]
            if d.name.endswith("_debug") and d.exists():
                shutil.rmtree(d)
    result = run(cfg, overwrite=args.overwrite)
    print(json.dumps({k: v for k, v in result.items() if k != "export"}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
