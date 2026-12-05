"""Composite rendered text onto a clean crop and make it look scanned (decided 2026-12-04).

Manga109 crops are already real scans; only our rendered text is unrealistically crisp. So the
target is never degraded. The input is made like this:
  1. blur the text layer (premultiplied, so outlines keep their colour at the soft edge)
  2. composite it onto the clean crop
  3. one JPEG pass on the whole input (4:4:4, no chroma subsampling)
  4. paste the clean crop back into every 8x8 JPEG block the blurred text doesn't touch, and
     everywhere outside the evaluation region E
After step 4 the input differs from the target only in text-touching blocks inside E, so every
difference is caused by the text, and run_eval's exact outside-E check (outside_tol 0) holds.
"""

from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image

BLOCK = 8


def place_layer(rgba: np.ndarray, xy: tuple[int, int], hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Put an RGBA layer at top-left `xy` on an HxW canvas.
    Returns (premultiplied colour float32 HxWx3, alpha float32 HxW in [0, 1])."""
    h, w = hw
    x, y = xy
    lh, lw = rgba.shape[:2]
    if x < 0 or y < 0 or x + lw > w or y + lh > h:
        raise ValueError(f"layer {lw}x{lh} at {xy} doesn't fit in {w}x{h}")
    a = np.zeros((h, w), np.float32)
    c = np.zeros((h, w, 3), np.float32)
    la = rgba[..., 3].astype(np.float32) / 255
    a[y:y + lh, x:x + lw] = la
    c[y:y + lh, x:x + lw] = rgba[..., :3].astype(np.float32) * la[..., None]
    return c, a


def blur_layer(color: np.ndarray, alpha: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    if sigma <= 0:
        return color, alpha
    k = 2 * int(np.ceil(3 * sigma)) + 1
    return (cv2.GaussianBlur(color, (k, k), sigma, borderType=cv2.BORDER_CONSTANT),
            cv2.GaussianBlur(alpha, (k, k), sigma, borderType=cv2.BORDER_CONSTANT))


def composite(base: np.ndarray, color: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    out = base.astype(np.float32) * (1 - alpha[..., None]) + color
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=int(quality), subsampling=0)
    buf.seek(0)
    with Image.open(buf) as im:
        return np.array(im.convert("RGB"))


def touched_blocks(alpha: np.ndarray, eps: float = 0.5 / 255) -> np.ndarray:
    """Bool HxW: True in every 8x8 block (aligned to the crop's origin) where alpha > eps."""
    h, w = alpha.shape
    hb, wb = -(-h // BLOCK), -(-w // BLOCK)
    pad = np.zeros((hb * BLOCK, wb * BLOCK), bool)
    pad[:h, :w] = alpha > eps
    blocks = pad.reshape(hb, BLOCK, wb, BLOCK).any(axis=(1, 3))
    return np.repeat(np.repeat(blocks, BLOCK, 0), BLOCK, 1)[:h, :w]


def make_input(target: np.ndarray, rgba: np.ndarray, xy: tuple[int, int], region: np.ndarray,
               blur_sigma: float = 0.0, jpeg_quality: int | None = None) -> np.ndarray:
    """The degraded input for one sample (see the module docstring). `region` is E (bool HxW)."""
    color, alpha = place_layer(rgba, xy, target.shape[:2])
    color, alpha = blur_layer(color, alpha, blur_sigma)
    out = composite(target, color, alpha)
    if jpeg_quality is not None:
        out = jpeg(out, jpeg_quality)
    keep = touched_blocks(alpha) & region
    return np.where(keep[..., None], out, target)
