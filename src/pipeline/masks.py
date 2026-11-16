"""Inpainting masks. Box vs. pixel mask is the Experiment 1 ablation, so it lives here once."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from src.pipeline.types import TextRegion

MASK_MODES = ("pixel", "box")


def box_mask(regions: Sequence[TextRegion], shape: tuple[int, int]) -> np.ndarray:
    """uint8 (H, W) mask, 255 inside every region's bounding box."""
    mask = np.zeros(shape, dtype=np.uint8)
    for r in regions:
        x0, y0, x1, y1 = r.bbox
        mask[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 255
    return mask


def dilate(mask: np.ndarray, px: int) -> np.ndarray:
    """Grow a mask by `px` pixels in every direction (square kernel)."""
    if px <= 0:
        return mask
    return cv2.dilate(mask, np.ones((2 * px + 1, 2 * px + 1), np.uint8))


def build_mask(regions: Sequence[TextRegion], shape: tuple[int, int], mode: str = "pixel",
               pixel_mask: np.ndarray | None = None, dilate_px: int = 0,
               exclude_sfx: bool = True) -> np.ndarray:
    """Mask of pixels to inpaint.

    mode="pixel": the detector's per-pixel text mask, restricted to the kept regions' boxes.
    mode="box":   filled bounding boxes.
    Regions flagged is_sfx are left out when exclude_sfx is set (sound effects are out of scope).
    """
    if mode not in MASK_MODES:
        raise ValueError(f"mask mode must be one of {MASK_MODES}, got {mode!r}")
    keep = [r for r in regions if not (exclude_sfx and r.is_sfx)]
    boxes = box_mask(keep, shape)
    if mode == "box":
        mask = boxes
    else:
        if pixel_mask is None:
            raise ValueError("mode='pixel' needs the detector's pixel mask")
        mask = np.where((pixel_mask > 127) & (boxes > 0), 255, 0).astype(np.uint8)
    return dilate(mask, dilate_px)
