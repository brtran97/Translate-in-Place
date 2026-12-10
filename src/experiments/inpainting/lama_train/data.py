"""Training data for Exp. 1 stage 2: synthetic samples with C3 or C4 masks, in a seeded stream.

Plan: plans/2026-12-09-stage2-train-split.md (local).

- SynthTrainSet(root, condition, seed) is indexed by (epoch, idx) tuples, never a bare int, so a
  sample's mask depends only on (seed, epoch, idx) (masks.py) and not on workers or batches.
  C4: input = input.png (text), mask = dilated text mask. C3: input = target.png (clean), mask =
  random strokes/boxes of the same area. target = target.png in both.
- StreamSampler yields one continuous multi-epoch stream of (epoch, idx): each epoch is
  epoch_order(n, seed, epoch), and batches run across epoch boundaries. It holds no position: the
  training loop computes the resume cursor with advance_cursor() from the samples it has consumed,
  so DataLoader prefetch can't move a saved cursor ahead of training.
- Val: read with epoch 0 and indices in order (val_keys).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import Dataset, Sampler

from src.data.synth.io import load_sample, sample_dirs
from src.experiments.inpainting.lama_train.masks import MaskConfig, sample_masks

_ORDER_TAG = 0x4F524452  # "ORDR"


def epoch_order(n: int, seed: int, epoch: int) -> np.ndarray:
    """The sample order of one epoch: a permutation of range(n) seeded by (seed, epoch)."""
    if seed < 0 or epoch < 0:
        raise ValueError(f"seed and epoch must be >= 0, got seed={seed}, epoch={epoch}")
    return np.random.default_rng([int(seed), int(epoch), _ORDER_TAG]).permutation(n)


def advance_cursor(epoch: int, position: int, count: int, n: int) -> tuple[int, int]:
    """The stream cursor after `count` more samples were consumed from (epoch, position)."""
    if n <= 0 or epoch < 0 or not 0 <= position < n or count < 0:
        raise ValueError(f"bad cursor ({epoch}, {position}) + {count} for n={n}")
    total = position + count
    return epoch + total // n, total % n


class StreamSampler(Sampler):
    """Endless (epoch, idx) stream from a cursor; stateless, so it can't run ahead of a checkpoint."""

    def __init__(self, n: int, seed: int, start: tuple[int, int] = (0, 0)):
        if n <= 0:
            raise ValueError("empty dataset")
        epoch, position = int(start[0]), int(start[1])
        if seed < 0 or epoch < 0:
            raise ValueError(f"seed and start epoch must be >= 0, got seed={seed}, epoch={epoch}")
        if not 0 <= position < n:
            raise ValueError(f"start position {position} outside 0..{n - 1}")
        self.n, self.seed, self.start = n, int(seed), (epoch, position)

    def __iter__(self) -> Iterator[tuple[int, int]]:
        epoch, pos = self.start
        while True:
            order = epoch_order(self.n, self.seed, epoch)
            for i in order[pos:]:
                yield epoch, int(i)
            epoch, pos = epoch + 1, 0


def val_keys(n: int) -> list[tuple[int, int]]:
    """Val/eval reading: epoch 0, every sample in order."""
    return [(0, i) for i in range(n)]


def check_complete(root: str | Path) -> None:
    """Refuse a split whose generator run didn't finish (config.yaml written first with complete:
    false). A root without config.yaml (hand-made test data) is accepted."""
    cfg_path = Path(root) / "config.yaml"
    if cfg_path.is_file():
        rec = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        if rec.get("complete") is not True:
            raise RuntimeError(f"{cfg_path} says complete: {rec.get('complete')!r}; the split is unfinished")


def _chw(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float().div_(255.0)


class SynthTrainSet(Dataset):
    def __init__(self, root: str | Path, condition: str, seed: int, mask_cfg: MaskConfig = MaskConfig(),
                 limit: int | None = None):
        if condition not in ("c3", "c4"):
            raise ValueError(f"condition must be 'c3' or 'c4', got {condition!r}")
        if seed < 0:
            raise ValueError(f"seed must be >= 0, got {seed}")
        check_complete(root)
        self.root, self.condition, self.seed, self.mask_cfg = Path(root), condition, int(seed), mask_cfg
        self.dirs = sample_dirs(root, limit)

    def __len__(self) -> int:
        return len(self.dirs)

    def __getitem__(self, key) -> dict:
        if not (isinstance(key, tuple) and len(key) == 2):
            raise TypeError(f"SynthTrainSet is indexed by (epoch, idx), got {key!r}; use StreamSampler or val_keys")
        epoch, idx = int(key[0]), int(key[1])
        if epoch < 0 or not 0 <= idx < len(self.dirs):
            raise IndexError(f"(epoch, idx) = {key!r}: epoch must be >= 0 and idx in 0..{len(self.dirs) - 1}")
        s = load_sample(self.dirs[idx])
        mask, info = sample_masks(s.mask_pixel, s.meta, self.seed, epoch, idx, self.condition, self.mask_cfg)
        inp = s.input if self.condition == "c4" else s.target
        return {
            "input": _chw(inp),
            "target": _chw(s.target),
            "mask": torch.from_numpy(mask[None].astype(np.float32)),
            "sample_id": s.sample_id,
            "background": s.background,
            "epoch": epoch,
            "idx": idx,
            "dilation": int(info["dilation"]),
            "area": int(info["area"]),
            "c4_area": int(info["c4_area"]),
            "area_ratio": float(info["area_ratio"]),
            "capped": bool(info["capped"]),
        }
