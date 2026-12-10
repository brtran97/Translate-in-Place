"""Checkpoints for stage 2 training (decision log I-4; plan plans/2026-12-10-stage2-debug-finetune.md, local).

- Files in the run's checkpoint folder: `ckpt_<step:08d>.pt` (rolling, the last `keep` kept), `final.pt` (written
  when the run reaches max_steps) and `DONE` (JSON with the step it was written at).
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
FINAL = "final.pt"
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
        torch.cuda.set_rng_state_all(state["cuda"])


# ------------------------------------------------------------------ config hash

def settings_hash(settings: dict) -> str:
    """SHA-256 of the training settings (canonical JSON). Operational settings are left out by the caller."""
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()


# ------------------------------------------------------------------ files

def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".part")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def rolling(ckpt_dir: Path) -> list[tuple[int, Path]]:
    """Rolling checkpoints, oldest first."""
    if not ckpt_dir.is_dir():
        return []
    found = [(int(m.group(1)), p) for p in ckpt_dir.iterdir() if (m := _CKPT.match(p.name))]
    return sorted(found)


def save(state: dict, ckpt_dir: Path, step: int, keep: int = 2, final: bool = False) -> Path:
    """Write a checkpoint atomically; prune rolling checkpoints to the newest `keep`. `final` writes final.pt."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / (FINAL if final else f"ckpt_{step:08d}.pt")
    _atomic_save(state, path)
    if not final:
        for _, old in rolling(ckpt_dir)[:-keep]:
            old.unlink()
    return path


def load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def latest(ckpt_dir: Path) -> tuple[dict, Path] | None:
    """The newest checkpoint that loads, or None if there are none.

    Files are tried newest first by modification time (steps only ever increase, also past a raised max_steps), so
    a resume normally reads one file. One that fails to load is skipped with a warning (atomic writes make that
    unlikely) and the next older one is tried; if checkpoint files exist but none loads, this raises rather than
    let the run start over from step 0."""
    candidates = [p for _, p in rolling(ckpt_dir)]
    if (ckpt_dir / FINAL).is_file():
        candidates.append(ckpt_dir / FINAL)
    for p in sorted(candidates, key=lambda q: q.stat().st_mtime, reverse=True):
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
