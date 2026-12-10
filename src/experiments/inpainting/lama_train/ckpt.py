"""Checkpoints for stage 2 training (decision log I-4; plan plans/2026-12-10-stage2-debug-finetune.md, local).

- Files in the run's checkpoint folder: `ckpt_<step:08d>.pt` (rolling, the last `keep` kept), `final_<step:08d>.pt`
  (written when the run reaches max_steps; only the newest is kept) and `DONE` (JSON with the step it was written at).
  Every name carries its step, so the newest checkpoint is chosen by step, never by file time (review of PR #24:
  equal or copied timestamps picked an older file).
- Writes are atomic: `<name>.part`, then os.replace. A leftover `.part` (job killed mid-write) is ignored.
- Everything saved loads with `torch.load(weights_only=True)` (the default since torch 2.6): RNG states are stored
  as plain ints / tuples / ByteTensors, never NumPy arrays (an np.random.get_state() tuple fails weights_only).
- `DONE` stores its step: a run exits at once only if done_step >= max_steps, so raising max_steps continues a
  finished run (e.g. the pilot becoming C3's run).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
from pathlib import Path

import numpy as np
import torch

_CKPT = re.compile(r"^ckpt_(\d{8})\.pt$")
_FINAL = re.compile(r"^final_(\d{8})\.pt$")
DONE = "DONE"


# ------------------------------------------------------------------ RNG state as plain types

def rng_state() -> dict:
    py = random.getstate()  # (version, tuple of 625 ints, gauss_next or None)
    np_state = np.random.get_state(legacy=False)  # dict; 'state' holds a uint32 key array
    np_plain = {"bit_generator": np_state["bit_generator"],
                "key": [int(x) for x in np_state["state"]["key"]], "pos": int(np_state["state"]["pos"]),
                "has_gauss": int(np_state["has_gauss"]), "gauss": float(np_state["gauss"])}
    out = {"python": [py[0], list(py[1]), py[2]], "numpy": np_plain, "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        out["cuda"] = torch.cuda.get_rng_state_all()
    return out


def set_rng_state(state: dict) -> None:
    py = state["python"]
    random.setstate((py[0], tuple(py[1]), py[2]))
    n = state["numpy"]
    np.random.set_state({"bit_generator": n["bit_generator"],
                         "state": {"key": np.array(n["key"], dtype=np.uint32), "pos": n["pos"]},
                         "has_gauss": n["has_gauss"], "gauss": n["gauss"]})
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        for i, s in enumerate(state["cuda"][:torch.cuda.device_count()]):  # the GPUs present (one per job here)
            torch.cuda.set_rng_state(s, i)


# ------------------------------------------------------------------ config hash

def settings_hash(settings: dict) -> str:
    """SHA-256 of the training settings (canonical JSON). Operational settings are left out by the caller."""
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()


# ------------------------------------------------------------------ files

def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".part")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _matching(ckpt_dir: Path, pattern: re.Pattern) -> list[tuple[int, Path]]:
    if not ckpt_dir.is_dir():
        return []
    return sorted((int(m.group(1)), p) for p in ckpt_dir.iterdir() if (m := pattern.match(p.name)))


def rolling(ckpt_dir: Path) -> list[tuple[int, Path]]:
    """Rolling checkpoints, oldest first."""
    return _matching(ckpt_dir, _CKPT)


def finals(ckpt_dir: Path) -> list[tuple[int, Path]]:
    """Final checkpoints, oldest first (normally one; an older one exists only during a write)."""
    return _matching(ckpt_dir, _FINAL)


def save(state: dict, ckpt_dir: Path, step: int, keep: int = 2, final: bool = False) -> Path:
    """Write a checkpoint atomically. Rolling: prune to the newest `keep`. Final: remove older finals after the write
    (a run continued past its first final, after max_steps was raised)."""
    if keep < 1:
        raise ValueError(f"keep must be >= 1, got {keep}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / (f"final_{step:08d}.pt" if final else f"ckpt_{step:08d}.pt")
    _atomic_save(state, path)
    old = [p for s, p in (finals(ckpt_dir) if final else rolling(ckpt_dir)[:-keep]) if p != path]
    for p in old:
        p.unlink()
    return path


def load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def latest(ckpt_dir: Path) -> tuple[dict, Path] | None:
    """The newest checkpoint that loads, or None if there are none.

    Ordered by the step in the file name (a final before a rolling checkpoint of the same step), so a resume normally
    reads one file. One that fails to load is skipped with a warning (atomic writes make that unlikely) and the next
    older one is tried; if checkpoint files exist but none loads, this raises rather than let the run start over."""
    candidates = [(s, 1, p) for s, p in finals(ckpt_dir)] + [(s, 0, p) for s, p in rolling(ckpt_dir)]
    for _, _, p in sorted(candidates, key=lambda t: (t[0], t[1]), reverse=True):
        try:
            return load(p), p
        except Exception as e:  # noqa: BLE001 - report and fall back to an older checkpoint
            print(f"warning: checkpoint {p} failed to load ({type(e).__name__}: {e}); trying an older one")
    if candidates:  # never restart from scratch over checkpoints that exist but don't load
        raise RuntimeError(f"{ckpt_dir}: {len(candidates)} checkpoint file(s), none loads; refusing to start over")
    return None


def read_done(ckpt_dir: Path) -> int | None:
    p = ckpt_dir / DONE
    if not p.is_file():
        return None
    return int(json.loads(p.read_text())["step"])


def write_done(ckpt_dir: Path, step: int) -> None:
    p = ckpt_dir / DONE
    tmp = p.with_name(DONE + ".part")
    tmp.write_text(json.dumps({"step": step}) + "\n")
    os.replace(tmp, p)


def clear_done(ckpt_dir: Path) -> None:
    (ckpt_dir / DONE).unlink(missing_ok=True)
