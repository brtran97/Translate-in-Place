"""Rule-based typesetting: fit English text into each region's (expanded) box.

Baseline only. Shape-aware fitting to the actual bubble is the stretch goal.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.pipeline.types import TextRegion

LINE_SPACING = 1.15


def load_font(path: str | Path | None, size: int) -> ImageFont.FreeTypeFont:
    """TrueType font at `size`; falls back to Pillow's built-in font if the file is missing."""
    if path and Path(path).exists():
        return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def wrap(text: str, font: ImageFont.FreeTypeFont, max_width: float) -> list[str] | None:
    """Greedy word wrap. Returns None if a single word is wider than max_width."""
    lines: list[str] = []
    for paragraph in text.split("\n"):
        line = ""
        for word in paragraph.split():
            if font.getlength(word) > max_width:
                return None
            candidate = f"{line} {word}".strip()
            if font.getlength(candidate) <= max_width:
                line = candidate
            else:
                lines.append(line)
                line = word
        if line:
            lines.append(line)
    return lines


def _line_height(font: ImageFont.FreeTypeFont) -> float:
    ascent, descent = font.getmetrics()
    return (ascent + descent) * LINE_SPACING


def fit_text(text: str, box_w: int, box_h: int, font_path: str | Path | None,
             min_size: int = 10, max_size: int = 48, pad: int = 4) -> tuple[int, list[str]]:
    """Largest font size in [min_size, max_size] whose wrapped text fits the box.

    Binary search, so it always terminates. If nothing fits, returns min_size with the
    best-effort wrap (text may overflow the box; the caller can log it).
    """
    avail_w, avail_h = max(1, box_w - 2 * pad), max(1, box_h - 2 * pad)
    best: tuple[int, list[str]] | None = None
    lo, hi = min_size, max_size
    while lo <= hi:
        mid = (lo + hi) // 2
        font = load_font(font_path, mid)
        lines = wrap(text, font, avail_w)
        if lines is not None and len(lines) * _line_height(font) <= avail_h:
            best = (mid, lines)
            lo = mid + 1
        else:
            hi = mid - 1
    if best is not None:
        return best
    font = load_font(font_path, min_size)
    lines = wrap(text, font, avail_w) or text.split()  # a word too long: one word per line
    return min_size, lines


def expand_box(bbox: tuple[int, int, int, int], frac: float, width: int, height: int) -> tuple[int, int, int, int]:
    """Grow a box by `frac` of its size (split evenly per side), clipped to the page."""
    x0, y0, x1, y1 = bbox
    dx, dy = (x1 - x0) * frac / 2, (y1 - y0) * frac / 2
    return (max(0, int(x0 - dx)), max(0, int(y0 - dy)), min(width, int(x1 + dx)), min(height, int(y1 + dy)))


def typeset(img: np.ndarray, regions: Sequence[TextRegion], font_path: str | Path | None,
            box_expand: float = 0.2, min_size: int = 10, max_size: int = 48) -> np.ndarray:
    """Draw each region's `text_en` centered in its expanded box. Sets `region.typeset_size`."""
    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)
    H, W = img.shape[:2]
    for r in regions:
        if r.is_sfx or not r.text_en.strip():
            continue
        x0, y0, x1, y1 = expand_box(r.bbox, box_expand, W, H)
        size, lines = fit_text(r.text_en, x1 - x0, y1 - y0, font_path, min_size, max_size)
        font = load_font(font_path, size)
        lh = _line_height(font)
        y = (y0 + y1) / 2 - len(lines) * lh / 2
        for line in lines:
            x = (x0 + x1) / 2 - font.getlength(line) / 2
            draw.text((x, y), line, font=font, fill=(0, 0, 0),
                      stroke_width=max(1, size // 10), stroke_fill=(255, 255, 255))
            y += lh
        r.typeset_size = size
    return np.asarray(pil)
