"""On-disk format of a synthetic text-removal sample (read by Exp. 1 evaluation, written by the generator).

    <root>/<sample_id>/
        input.png       text rendered onto the crop (RGB)
        target.png      the clean crop (RGB); for bubble samples it includes the drawn empty bubble
        mask_pixel.png  0/255, every pixel the rendered text touches (undilated)
        mask_box.png    0/255, the text's bounding box(es); contains mask_pixel
        meta.json       at least {"background": one of BACKGROUNDS}
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

BACKGROUNDS = ("white_bubble", "screentone", "line_art", "dark_fill")
FILES = ("input.png", "target.png", "mask_pixel.png", "mask_box.png", "meta.json")


@dataclass
class Sample:
    sample_id: str
    input: np.ndarray       # uint8 HxWx3
    target: np.ndarray      # uint8 HxWx3
    mask_pixel: np.ndarray  # bool HxW
    mask_box: np.ndarray    # bool HxW
    meta: dict = field(default_factory=dict)

    @property
    def background(self) -> str:
        return self.meta["background"]


def _mask(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        m = np.array(im.convert("L"))
    bad = ~np.isin(m, (0, 255))
    if bad.any():
        raise ValueError(f"{path}: mask must be 0/255, found {int(bad.sum())} other values")
    return m == 255


def _rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def load_sample(sample_dir: str | Path) -> Sample:
    """Load and validate one sample directory."""
    d = Path(sample_dir)
    missing = [f for f in FILES if not (d / f).is_file()]
    if missing:
        raise FileNotFoundError(f"{d}: missing {', '.join(missing)}")
    s = Sample(sample_id=d.name, input=_rgb(d / "input.png"), target=_rgb(d / "target.png"),
               mask_pixel=_mask(d / "mask_pixel.png"), mask_box=_mask(d / "mask_box.png"),
               meta=json.loads((d / "meta.json").read_text(encoding="utf-8")))
    shape = s.input.shape[:2]
    for name in ("target", "mask_pixel", "mask_box"):
        if getattr(s, name).shape[:2] != shape:
            raise ValueError(f"{d}: {name} is {getattr(s, name).shape[:2]}, input is {shape}")
    if not s.mask_pixel.any():
        raise ValueError(f"{d}: mask_pixel is empty")
    if (s.mask_pixel & ~s.mask_box).any():
        raise ValueError(f"{d}: mask_pixel extends outside mask_box")
    if s.meta.get("background") not in BACKGROUNDS:
        raise ValueError(f"{d}: meta.json background must be one of {BACKGROUNDS}, got {s.meta.get('background')!r}")
    return s


def sample_dirs(root: str | Path, limit: int | None = None) -> list[Path]:
    """Every non-hidden subfolder of `root`, sorted. Each one must be a complete sample:
    load_sample raises on missing files, so a half-written sample can't drop out silently.
    The generator should write each sample to a temporary folder and rename it when complete.
    That temporary folder must be hidden (name starting with '.') or live outside `root`: any
    visible subfolder counts as a sample, and an incomplete one raises."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"sample root not found: {root}")
    dirs = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    if not dirs:
        raise FileNotFoundError(f"no sample folders under {root}")
    return dirs[:limit]


def iter_samples(root: str | Path, limit: int | None = None) -> Iterator[Sample]:
    """Samples under `root`, sorted by sample id."""
    for d in sample_dirs(root, limit):
        yield load_sample(d)


def save_sample(root: str | Path, s: Sample) -> Path:
    """Write a sample in the format above. Returns its directory."""
    d = Path(root) / s.sample_id
    d.mkdir(parents=True, exist_ok=True)
    Image.fromarray(s.input).save(d / "input.png")
    Image.fromarray(s.target).save(d / "target.png")
    Image.fromarray(s.mask_pixel.astype(np.uint8) * 255).save(d / "mask_pixel.png")
    Image.fromarray(s.mask_box.astype(np.uint8) * 255).save(d / "mask_box.png")
    (d / "meta.json").write_text(json.dumps(s.meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return d
