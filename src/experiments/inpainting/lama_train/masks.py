# Parts of this file are adapted from LaMa (https://github.com/advimman/lama, commit 786f5936),
# Copyright 2021 Samsung Research, licensed under the Apache License, Version 2.0; modified for this project
# as described below. See NOTICE.
"""Training masks for Exp. 1 stage 2: C4's text masks and C3's area-matched random masks.

Plan: plans/2026-12-09-stage2-train-split.md (local). Only the mask differs between C3 and C4:

C4  the sample's pixel text mask, dilated by d px, d uniform in MaskConfig.dilate_px (0-8, decided
    2026-12-09). Square kernel, the same `dilate` as the evaluation region E.
C3  LaMa-style random strokes or boxes (big-lama's MixedMaskGenerator: irregular and box masks with
    equal probability), grown until their area is within +-area_tol of the C4 mask the same sample
    gets in the same epoch (paired per sample). Big-lama's own masks cover 10-50% of a 256 image;
    text masks cover ~0.1-25% of a 512 crop, so the shape grammar is kept and the sizes are scaled
    to the area still to fill.

Placement: C3 primitives start inside the allowed region: the crop minus an edge margin, or for
white_bubble samples the bubble interior polygon eroded by bubble_erode_px (2 px keeps C3 off the
anti-aliased outline rim). If C4's area exceeds region_cap of that region, C3's goal is capped there
and the sample is flagged `capped`.

Determinism: every draw comes from mask_rng(seed, epoch, idx, stream). Stream 0 (the dilation) is
shared by C3 and C4, stream 1 is C3's shape. Masks depend on nothing else: not on DataLoader
workers, batch composition or resume.

The stroke and box primitives port `make_random_irregular_mask` (L22-49) and
`make_random_rectangle_mask` (L72-83) of advimman/lama
`saicinpainting/training/data/masks.py` at 786f5936 (Apache-2.0), with an explicit RNG instead of
the global np.random, anchors inside the region, and sizes from the area budget. The upstream
module can't be imported here (it pulls SegmentationMask, i.e. detectron2).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from src.pipeline.masks import dilate

STREAM_DILATION = 0
STREAM_C3 = 1
_MASK_TAG = 0x4D41534B  # "MASK": keeps mask streams apart from other seeded streams


@dataclass(frozen=True)
class MaskConfig:
    """Mask sampler settings (serialized into stats configs and training checkpoints)."""
    dilate_px: tuple[int, int] = (0, 8)        # C4 dilation, inclusive range (decided 2026-12-09)
    area_tol: float = 0.10                     # C3 area within +-10% of C4's (paired per sample)
    edge_margin_px: int = 8                    # open-crop region margin, as for text placement
    bubble_erode_px: int = 2                   # C3 bubble region = interior polygon eroded by this
    region_cap: float = 0.9                    # C3 goal at most this share of its region
    stroke_p: float = 0.5                      # strokes vs. boxes (big-lama: irregular_proba = box_proba = 1)
    strokes: tuple[int, int] = (1, 5)          # strokes per mask (big-lama: min_times 1, max_times 5)
    segments: tuple[int, int] = (1, 5)         # segments per stroke (upstream: 1 + randint(5))
    max_angle: int = 4                         # upstream: angle = 0.01 + randint(max_angle) rad
    width_frac: tuple[float, float] = (0.12, 0.45)  # brush width / sqrt(stroke budget)
    boxes: tuple[int, int] = (1, 3)            # boxes per mask (big-lama: min_times 1, max_times 3)
    box_aspect_max: float = 4.0                # box w/h in [1/a, a]
    min_px: int = 3                            # floor for brush width and box side
    shrink: float = 0.6                        # budget factor per redraw of an overshooting primitive
    redraw_tries: int = 8
    max_primitives: int = 64

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "MaskConfig":
        d = dict(d or {})
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown MaskConfig keys: {sorted(unknown)}")
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def mask_rng(seed: int, epoch: int, idx: int, stream: int) -> np.random.Generator:
    key = [int(seed), int(epoch), int(idx), int(stream)]
    if min(key) < 0:
        raise ValueError(f"seed, epoch, idx and stream must be >= 0, got {key}")
    return np.random.default_rng([*key, _MASK_TAG])


def draw_dilation(seed: int, epoch: int, idx: int, cfg: MaskConfig) -> int:
    lo, hi = cfg.dilate_px
    return int(mask_rng(seed, epoch, idx, STREAM_DILATION).integers(lo, hi + 1))


def c4_mask(mask_pixel: np.ndarray, d: int) -> np.ndarray:
    """The text mask dilated by d px (square kernel, as src/eval/image_metrics.eval_region)."""
    m = mask_pixel.astype(bool)
    if d <= 0:
        return m.copy()
    return dilate(m.astype(np.uint8) * 255, d) > 0


# ---------------------------------------------------------------- regions

def open_region(shape: tuple[int, int], margin: int) -> np.ndarray:
    h, w = shape
    r = np.zeros((h, w), bool)
    r[margin:h - margin, margin:w - margin] = True
    return r


def bubble_region(polygon: list, shape: tuple[int, int], erode_px: int) -> np.ndarray:
    """The bubble's white interior (meta.bubble.interior_polygon) eroded by erode_px. The polygon's
    1 px rim holds anti-aliased outline pixels, so the erosion keeps C3's holes on paper."""
    r = np.zeros(shape, np.uint8)
    cv2.fillPoly(r, [np.asarray(polygon, np.int32).reshape(-1, 2)], 1)
    if erode_px > 0:
        r = cv2.erode(r, np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8))
    return r.astype(bool)


def c3_region(meta: dict, shape: tuple[int, int], cfg: MaskConfig) -> np.ndarray:
    if meta.get("background") == "white_bubble":
        bubble = meta.get("bubble") or {}
        if not bubble.get("interior_polygon"):
            raise ValueError(f"white_bubble sample without bubble.interior_polygon: {meta.get('book')} {meta.get('page')}")
        region = bubble_region(bubble["interior_polygon"], shape, cfg.bubble_erode_px)
    else:
        region = open_region(shape, cfg.edge_margin_px)
    if not region.any():
        raise ValueError("empty C3 region")
    return region


# ---------------------------------------------------------------- primitives (ported from upstream)

def _anchor(free: np.ndarray, region: np.ndarray, rng: np.random.Generator) -> tuple[int, int]:
    """A random (x, y) inside the region, preferring pixels not yet masked."""
    src = free if free.any() else region
    ys, xs = np.nonzero(src)
    i = int(rng.integers(len(xs)))
    return int(xs[i]), int(ys[i])


def stroke(shape: tuple[int, int], budget: float, start: tuple[int, int], rng: np.random.Generator,
           cfg: MaskConfig, stroke_index: int = 0) -> np.ndarray:
    """One brush stroke: upstream's random walk of 1-5 line segments, with width and total length
    set so width x length ~ budget. Angle rule as upstream (L33-35): every raw angle
    0.01 + randint(max_angle) points right (sin > 0), and even strokes (stroke_index % 2 == 0)
    mirror all their segments to the left, so each stroke drifts one way."""
    h, w = shape
    out = np.zeros((h, w), np.uint8)
    side = math.sqrt(max(budget, 1.0))
    width = max(cfg.min_px, int(round(rng.uniform(*cfg.width_frac) * side)))
    n_seg = int(rng.integers(cfg.segments[0], cfg.segments[1] + 1))
    total = max(1.0, budget / width)
    parts = rng.uniform(0.5, 1.5, n_seg)
    lengths = total * parts / parts.sum()
    x, y = start
    flip = stroke_index % 2 == 0
    for j in range(n_seg):
        angle = 0.01 + int(rng.integers(cfg.max_angle))
        if flip:
            angle = 2 * math.pi - angle
        ex = int(np.clip(x + lengths[j] * math.sin(angle), 0, w - 1))
        ey = int(np.clip(y + lengths[j] * math.cos(angle), 0, h - 1))
        cv2.line(out, (x, y), (ex, ey), 1, width)
        x, y = ex, ey
    return out.astype(bool)


def box(shape: tuple[int, int], budget: float, center: tuple[int, int], bbox: tuple[int, int, int, int],
        rng: np.random.Generator, cfg: MaskConfig) -> np.ndarray:
    """One rectangle of area ~ budget, random aspect, centred on an anchor, clamped to the region's
    bounding box (upstream draws width and height independently in [min, max] instead)."""
    h, w = shape
    x0, y0, x1, y1 = bbox
    a = math.exp(rng.uniform(-math.log(cfg.box_aspect_max), math.log(cfg.box_aspect_max)))
    bw = max(cfg.min_px, min(x1 - x0, int(round(math.sqrt(budget * a)))))
    bh = max(cfg.min_px, min(y1 - y0, int(round(budget / bw))))
    cx, cy = center
    left = int(np.clip(cx - bw // 2, x0, max(x0, x1 - bw)))
    top = int(np.clip(cy - bh // 2, y0, max(y0, y1 - bh)))
    out = np.zeros((h, w), bool)
    out[top:top + bh, left:left + bw] = True
    return out


# ---------------------------------------------------------------- C3

def c3_mask(shape: tuple[int, int], target_area: int, rng: np.random.Generator, region: np.ndarray,
            cfg: MaskConfig = MaskConfig()) -> tuple[np.ndarray, dict]:
    """Strokes or boxes inside `region`, grown until the area is within +-area_tol of the goal
    (target_area, or region_cap x the region if that is smaller). Returns (mask, info)."""
    if target_area <= 0:
        raise ValueError(f"target_area must be > 0, got {target_area}")
    region = region.astype(bool)
    region_area = int(region.sum())
    if region_area == 0:
        raise ValueError("empty region")
    cap = int(math.floor(cfg.region_cap * region_area))
    capped = target_area > cap
    goal = min(int(target_area), cap)
    lo, hi = (1 - cfg.area_tol) * goal, (1 + cfg.area_tol) * goal
    kind = "strokes" if rng.random() < cfg.stroke_p else "boxes"
    span = cfg.strokes if kind == "strokes" else cfg.boxes
    planned = int(rng.integers(span[0], span[1] + 1))
    ys, xs = np.nonzero(region)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

    mask = np.zeros(shape, bool)
    area, n_prim, redraws = 0, 0, 0
    while area < lo and n_prim < cfg.max_primitives:
        left = max(1, planned - n_prim)
        budget = (goal - area) / left
        best, best_err = None, abs(goal - area)  # "add nothing" is the fallback
        accepted = False
        for t in range(cfg.redraw_tries):
            anchor = _anchor(region & ~mask, region, rng)
            prim = (stroke(shape, budget, anchor, rng, cfg, stroke_index=n_prim) if kind == "strokes"
                    else box(shape, budget, anchor, bbox, rng, cfg)) & region
            new = mask | prim
            a = int(new.sum())
            if a <= hi:
                best, accepted = new, True
                break
            redraws += 1
            if abs(a - goal) < best_err:
                best, best_err = new, abs(a - goal)
            budget *= cfg.shrink
        n_prim += 1
        if best is None:
            break  # every redraw overshot by more than adding nothing misses: stop below the goal
        mask = best
        area = int(mask.sum())
        if not accepted:
            break  # closest overshoot kept
    if not mask.any():
        raise RuntimeError(f"C3 mask empty (goal {goal}, region {region_area})")
    within = lo <= area <= hi
    return mask, {"kind": kind, "goal": goal, "area": area, "capped": bool(capped), "within_tol": bool(within),
                  "primitives": n_prim, "redraws": redraws}


# ---------------------------------------------------------------- per sample

def sample_masks(mask_pixel: np.ndarray, meta: dict, seed: int, epoch: int, idx: int, condition: str,
                 cfg: MaskConfig = MaskConfig()) -> tuple[np.ndarray, dict]:
    """The training mask for one (seed, epoch, sample) under `condition` ('c3' or 'c4'), plus
    bookkeeping. C3 and C4 share the dilation draw, so C3's area goal is C4's mask area."""
    if condition not in ("c3", "c4"):
        raise ValueError(f"condition must be 'c3' or 'c4', got {condition!r}")
    d = draw_dilation(seed, epoch, idx, cfg)
    m4 = c4_mask(mask_pixel, d)
    a4 = int(m4.sum())
    info = {"dilation": d, "c4_area": a4}
    if condition == "c4":
        return m4, {**info, "area": a4, "area_ratio": 1.0, "capped": False, "within_tol": True, "kind": "text"}
    region = c3_region(meta, mask_pixel.shape, cfg)
    m3, i3 = c3_mask(mask_pixel.shape, a4, mask_rng(seed, epoch, idx, STREAM_C3), region, cfg)
    return m3, {**info, **i3, "area_ratio": i3["area"] / a4}
