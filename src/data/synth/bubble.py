"""Empty speech bubbles for white_bubble samples.

A bubble is an ellipse with a smooth random wobble in its radius, or a rounded-rectangle
narration box, optionally with a tail. It has a white interior and an anti-aliased black outline.
It is drawn into the clean crop, so it is part of target.png. The interior polygon is
kept for meta.json: stage 2's C3 random-mask sampler keeps its holes inside it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

SS = 4  # supersampling factor for anti-aliasing


@dataclass
class Bubble:
    shape: str                    # "ellipse" | "box"
    center: tuple[float, float]   # x, y in crop pixels
    size: tuple[float, float]     # ellipse semi-axes or box half-sizes
    outline_px: float
    tail: dict | None
    coverage: np.ndarray          # float32 HxW, 1 inside the outer edge (outline + interior)
    interior: np.ndarray          # float32 HxW, 1 in the white interior
    interior_polygon: list[list[int]]

    def meta(self) -> dict:
        return {"shape": self.shape, "center": [round(v, 1) for v in self.center],
                "size": [round(v, 1) for v in self.size], "outline_px": round(self.outline_px, 2),
                "tail": self.tail, "interior_polygon": self.interior_polygon}


def _ellipse_pts(cx, cy, a, b, rng: np.random.Generator, wobble: float, n: int = 256) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = np.ones_like(t)
    for k in range(2, 6):
        r += rng.uniform(0, wobble) * np.cos(k * t + rng.uniform(0, 2 * np.pi))
    return np.stack([cx + a * r * np.cos(t), cy + b * r * np.sin(t)], 1)


def _box_pts(cx, cy, hw, hh, radius, n_arc: int = 16) -> np.ndarray:
    pts = []
    for (sx, sy, a0) in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        ox, oy = cx + sx * (hw - radius), cy + sy * (hh - radius)
        for a in np.linspace(math.radians(a0), math.radians(a0 + 90), n_arc):
            pts.append((ox + radius * math.cos(a), oy + radius * math.sin(a)))
    return np.array(pts)


def _tail_pts(outline: np.ndarray, center: tuple[float, float], rng: np.random.Generator,
              length: float, base: float) -> tuple[np.ndarray, dict]:
    """A slightly curved wedge leaving the outline at a random point, pointing outward."""
    i = rng.integers(len(outline))
    p = outline[i]
    d = p - np.asarray(center)
    d = d / (np.linalg.norm(d) + 1e-6)
    ang = rng.uniform(-0.6, 0.6)
    rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    d = rot @ d
    nrm = np.array([-d[1], d[0]])
    root = p - d * base  # start inside the bubble so the wedge joins it seamlessly
    tip = p + d * length
    bend = rng.uniform(-0.3, 0.3) * length
    t = np.linspace(0, 1, 16)[:, None]
    # both sides taper linearly from the base to the tip and bend sideways together
    curve = 4 * t * (1 - t) * bend * nrm
    left = (1 - t) * (root + nrm * base / 2) + t * tip + curve
    right = (1 - t) * (root - nrm * base / 2) + t * tip + curve
    poly = np.concatenate([left, right[::-1]])
    return poly, {"tip": [round(float(tip[0]), 1), round(float(tip[1]), 1)], "length": round(length, 1),
                  "base": round(base, 1)}


def _raster(polys: list[np.ndarray], h: int, w: int) -> np.ndarray:
    m = np.zeros((h * SS, w * SS), np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.round(p * SS).astype(np.int32)], 255)
    return m


def make_bubble(crop_hw: tuple[int, int], text_wh: tuple[int, int], rng: np.random.Generator,
                cfg: dict, center: tuple[float, float] | None = None) -> Bubble | None:
    """A bubble around a text block of size text_wh, placed at `center` (random if None).
    Returns None if it can't fit fully inside the crop."""
    h, w = crop_hw
    tw, th = text_wh
    margin = cfg.get("edge_margin_px", 4)
    outline = float(rng.uniform(*cfg.get("outline_px", [1.5, 4.0])))
    pad = float(rng.uniform(*cfg.get("pad_frac", [0.3, 0.6]))) * cfg["font_px"]
    is_box = rng.random() < cfg.get("box_p", 0.2)
    if is_box:
        hw, hh = tw / 2 + pad + outline, th / 2 + pad + outline
        radius = float(rng.uniform(0.1, 0.3)) * min(hw, hh)
        size = (hw, hh)
    else:
        # the smallest ellipse with the text box's aspect that contains it scales it by sqrt(2);
        # a little extra keeps the wobble from cutting the corners
        f = math.sqrt(2) * 1.06
        a, b = (tw / 2 + pad) * f + outline, (th / 2 + pad) * f + outline
        # real bubbles are rarely thinner than ~1:1.8, even around a single long column
        ratio = cfg.get("max_aspect", 1.8)
        a, b = max(a, b / ratio), max(b, a / ratio)
        size = (a, b)
    has_tail = rng.random() < cfg.get("tail_p", 0.5) and not is_box  # narration boxes have no tail
    tail_len = float(rng.uniform(0.3, 0.7)) * min(size) if has_tail else 0.0
    reach_x, reach_y = size[0] + tail_len, size[1] + tail_len
    if center is None:
        lo_x, hi_x = margin + reach_x, w - margin - reach_x
        lo_y, hi_y = margin + reach_y, h - margin - reach_y
        if lo_x > hi_x or lo_y > hi_y:
            if not has_tail:
                return None
            has_tail, tail_len = False, 0.0  # retry without a tail
            lo_x, hi_x = margin + size[0], w - margin - size[0]
            lo_y, hi_y = margin + size[1], h - margin - size[1]
            if lo_x > hi_x or lo_y > hi_y:
                return None
        center = (float(rng.uniform(lo_x, hi_x)), float(rng.uniform(lo_y, hi_y)))
    cx, cy = center
    if is_box:
        pts = _box_pts(cx, cy, size[0], size[1], radius)
    else:
        pts = _ellipse_pts(cx, cy, size[0], size[1], rng, cfg.get("wobble", 0.02))
    polys = [pts]
    tail = None
    if has_tail:
        tpoly, tail = _tail_pts(pts, center, rng, tail_len, float(rng.uniform(0.2, 0.4)) * min(size))
        polys.append(tpoly)
    outer = _raster(polys, h, w)
    k = max(1, round(outline * SS))
    inner = cv2.erode(outer, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    cov = cv2.resize(outer.astype(np.float32) / 255, (w, h), interpolation=cv2.INTER_AREA)
    inn = cv2.resize(inner.astype(np.float32) / 255, (w, h), interpolation=cv2.INTER_AREA)
    # it must sit fully inside the crop, clear of the edge
    edge = np.ones((h, w), bool)
    edge[margin:h - margin, margin:w - margin] = False
    if (cov[edge] > 0).any():
        return None
    contours, _ = cv2.findContours((inn > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 1.0, True)
    return Bubble("box" if is_box else "ellipse", (cx, cy), size, outline, tail, cov, inn,
                  c.reshape(-1, 2).tolist())


def draw_bubble(img: np.ndarray, b: Bubble) -> np.ndarray:
    """Draw the bubble (black outline, white interior) onto an RGB uint8 crop."""
    out = img.astype(np.float32) * (1 - b.coverage[..., None])          # outline area -> black
    out = out * (1 - b.interior[..., None]) + 255.0 * b.interior[..., None]  # interior -> white
    return np.clip(np.round(out), 0, 255).astype(np.uint8)
