"""Render a Japanese text block onto a transparent RGBA layer (synthetic text-removal data).

Pillow here has no raqm, so it can't apply the OpenType 'vert' feature. Vertical text is laid
out by hand, one character cell at a time: top to bottom, columns right to left.
  - punctuation with a Unicode vertical presentation form is swapped for it (、 -> ︑, 「 -> ﹁, … -> ︙)
  - glyphs that have none (ー, 〜, ─, ...) are drawn rotated 90 degrees clockwise
  - small kana are nudged up and right, toward where vertical fonts place them
  - "!!", "!?" and 1-2 digit numbers share one cell, side by side (tate-chu-yoko)
  - simple kinsoku: closing punctuation and small kana never start a column (they hang)

The transparent-layer approach (draw the lettering on an RGBA layer, take the mask from its
alpha so outlines count as text) and the style presets follow the partner's scripts/add_text.py.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

VERTICAL_FORMS = {
    "、": "︑", "。": "︒", "，": "︐", "：": "︓", "；": "︔",
    "「": "﹁", "」": "﹂", "『": "﹃", "』": "﹄", "（": "︵", "）": "︶",
    "【": "︻", "】": "︼", "〔": "︹", "〕": "︺", "〈": "︿", "〉": "﹀", "《": "︽", "》": "︾",
    "｛": "︷", "｝": "︸", "…": "︙", "‥": "︰",
}
ROTATE = set("ー〜～─―—－-=＝~→←")
SMALL_KANA = set("ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ")
NO_LINE_START = set("、。，．：；」』）】〕〉》！？!?‼⁉…‥ー〜～") | SMALL_KANA
NO_LINE_START |= {VERTICAL_FORMS[c] for c in list(NO_LINE_START) if c in VERTICAL_FORMS}  # ︑ ︒ ﹂ ...
EM_ASCENT = 0.88  # CJK fonts put the ideographic em box from -0.12 em to +0.88 em around the baseline

_DOT_RUN = re.compile(r"[.．･・]{2,}")
_BANG_RUN = re.compile(r"[!?！？]{2,}")
_ASCII_ALPHA = re.compile(r"[A-Za-zＡ-Ｚａ-ｚ]")
_LETTER = re.compile(r"[\u3041-\u3096\u30a1-\u30fa\u4e00-\u9fff\u3400-\u4dbf々〆]")  # no ー・ or marks
_FW_DIGITS = str.maketrans("0123456789", "０１２３４５６７８９")


def normalize(text: str) -> str:
    """Clean a Manga109 transcription for rendering.

    Drops whitespace; dot runs ("...", "･･･", "・・・") become "…" (one per three dots, at least
    one); lone half-width ! and ? become full-width. Pairs like "!!"/"!?" stay half-width so they
    can share a cell; longer !/? runs are cut into such pairs by tokenize."""
    text = re.sub(r"\s+", "", text)
    text = _DOT_RUN.sub(lambda m: "…" * max(1, round(len(m.group()) / 3)), text)
    text = _BANG_RUN.sub(lambda m: m.group().replace("！", "!").replace("？", "?"), text)
    text = re.sub(r"(?<![!?])!(?![!?])", "！", text)
    text = re.sub(r"(?<![!?])\?(?![!?])", "？", text)
    return text


@dataclass(frozen=True)
class Cell:
    text: str   # one glyph, or two for a shared (tate-chu-yoko) cell
    kind: str   # "upright" | "rotate" | "small" | "pair"


def tokenize(text: str, vertical: bool = True) -> list[Cell]:
    """Split normalized text into character cells. Horizontal text keeps every glyph upright, one
    per cell, with full-width digits and !/?; only vertical text shares cells (tate-chu-yoko)."""
    cells: list[Cell] = []
    i = 0
    while i < len(text):
        c = text[i]
        if c in "!?":  # a run of half-width !/? -> pairs
            j = i
            while j < len(text) and text[j] in "!?":
                j += 1
            run = text[i:j]
            if not vertical:  # horizontal: one full-width mark per cell
                cells.extend(Cell(ch, "upright") for ch in run.translate(str.maketrans("!?", "！？")))
                i = j
                continue
            for k in range(0, len(run), 2):
                chunk = run[k:k + 2]
                cells.append(Cell(chunk, "pair") if len(chunk) == 2 else Cell(chunk.translate(
                    str.maketrans("!?", "！？")), "upright"))
            i = j
            continue
        if c.isascii() and c.isdigit():
            j = i
            while j < len(text) and text[j].isascii() and text[j].isdigit():
                j += 1
            run = text[i:j]
            if vertical and len(run) <= 2:
                cells.append(Cell(run, "pair") if len(run) == 2 else Cell(run.translate(_FW_DIGITS), "upright"))
            else:
                cells.extend(Cell(d, "upright") for d in run.translate(_FW_DIGITS))
            i = j
            continue
        if vertical and c in VERTICAL_FORMS:
            cells.append(Cell(VERTICAL_FORMS[c], "upright"))
        elif vertical and c in ROTATE:
            cells.append(Cell(c, "rotate"))
        elif vertical and c in SMALL_KANA:
            cells.append(Cell(c, "small"))
        else:
            cells.append(Cell(c, "upright"))
        i += 1
    return cells


def usable(text: str, cmap: set[int], min_len: int = 2, max_len: int = 30) -> bool:
    """True if the normalized text has a usable length, at least two kana/kanji (no
    punctuation-only strings like "……"), no Latin letters, and every glyph (after vertical-form
    substitution) is in the font."""
    if _ASCII_ALPHA.search(text) or len(_LETTER.findall(text)) < 2:
        return False
    n = len(tokenize(text))
    if not (min_len <= n <= max_len):
        return False
    glyphs = {ch for cell in tokenize(text, True) + tokenize(text, False) for ch in cell.text}
    return all(ord(ch) in cmap for ch in glyphs)


def break_columns(cells: list[Cell], max_per_col: int) -> list[list[Cell]]:
    """Balanced columns of at most max_per_col cells (one more if a cell hangs by kinsoku)."""
    if not cells:
        return []
    n_cols = math.ceil(len(cells) / max_per_col)
    per = math.ceil(len(cells) / n_cols)
    cols: list[list[Cell]] = []
    i = 0
    while i < len(cells):
        col = cells[i:i + per]
        i += per
        while i < len(cells) and cells[i].text[0] in NO_LINE_START:  # hang it at the column end
            col.append(cells[i])
            i += 1
        cols.append(col)
    return cols


@dataclass(frozen=True)
class TextStyle:
    font_path: str
    font_px: int
    fill: int                   # gray level of the letters
    stroke: int | None = None   # gray level of the outline, None for no outline
    stroke_px: int = 0
    vertical: bool = True
    max_per_col: int = 8        # cells per column (vertical) or per row (horizontal)
    letter_spacing: float = 0.05  # extra gap between cells, fraction of font_px
    line_spacing: float = 0.25    # extra gap between columns/rows, fraction of font_px
    rotation: float = 0.0       # degrees, counter-clockwise, applied to the whole block

    def to_dict(self) -> dict:
        return asdict(self)


@lru_cache(maxsize=64)
def _font(path: str, px: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, px)


@lru_cache(maxsize=8)
def font_cmap(path: str) -> frozenset[int]:
    from fontTools.ttLib import TTFont
    with TTFont(path, lazy=True) as tt:
        return frozenset(tt.getBestCmap())


def _cell_tile(cell: Cell, style: TextStyle, color: int, stroke: int | None) -> Image.Image:
    """One character cell as a square RGBA tile; the em box sits at [pad, pad + s] on both axes,
    so a 90-degree rotation maps it onto itself."""
    s = style.font_px
    pad = style.stroke_px + 2
    size = s + 2 * pad
    tile = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(tile)
    kw = dict(fill=(color, color, color, 255))
    if stroke is not None and style.stroke_px > 0:
        kw.update(stroke_width=style.stroke_px, stroke_fill=(stroke, stroke, stroke, 255))
    base_y = pad + EM_ASCENT * s
    if cell.kind == "pair":
        font = _font(style.font_path, max(1, round(0.8 * s)))
        d.text((pad + s / 2, base_y - 0.1 * s), cell.text, font=font, anchor="ms", **kw)
    else:
        font = _font(style.font_path, s)
        dx, dy = (0.12 * s, -0.12 * s) if cell.kind == "small" else (0.0, 0.0)
        d.text((pad + dx, base_y + dy), cell.text, font=font, anchor="ls", **kw)
    if cell.kind == "rotate":
        tile = tile.transpose(Image.Transpose.ROTATE_270)  # 90 degrees clockwise
    return tile


def _draw_vertical(style: TextStyle, cols: list[list[Cell]], color: int, stroke: int | None,
                   layer: Image.Image) -> None:
    s, pad = style.font_px, style.stroke_px + 2
    pitch_y = s * (1 + style.letter_spacing)
    pitch_x = s * (1 + style.line_spacing)
    x_right = layer.width - pad - s  # em box of the first (rightmost) column
    for ci, col in enumerate(cols):
        x = round(x_right - ci * pitch_x) - pad
        for ri, cell in enumerate(col):
            y = round(pad + ri * pitch_y) - pad
            tile = _cell_tile(cell, style, color, stroke)
            layer.alpha_composite(tile, (x, y))


def _draw_horizontal(style: TextStyle, rows: list[list[Cell]], color: int, stroke: int | None,
                     layer: Image.Image) -> None:
    s, pad = style.font_px, style.stroke_px + 2
    font = _font(style.font_path, s)
    d = ImageDraw.Draw(layer)
    kw = dict(fill=(color, color, color, 255))
    if stroke is not None and style.stroke_px > 0:
        kw.update(stroke_width=style.stroke_px, stroke_fill=(stroke, stroke, stroke, 255))
    pitch_y = s * (1 + style.line_spacing)
    for ri, row in enumerate(rows):
        text = "".join(c.text for c in row)
        d.text((layer.width / 2, pad + ri * pitch_y + EM_ASCENT * s), text, font=font, anchor="ms", **kw)


def render_block(text: str, style: TextStyle) -> tuple[np.ndarray, dict]:
    """Render normalized `text` as one block. Returns (RGBA uint8 HxWx4 cropped to the ink,
    layout info). Outlines are drawn in a first pass and letters in a second, so a neighbour's
    outline never covers a letter."""
    cells = tokenize(text, style.vertical)
    lines = break_columns(cells, style.max_per_col)
    s, pad = style.font_px, style.stroke_px + 2
    longest = max(len(line) for line in lines)
    if style.vertical:
        w = math.ceil(s + (len(lines) - 1) * s * (1 + style.line_spacing)) + 2 * pad
        h = math.ceil(s + (longest - 1) * s * (1 + style.letter_spacing)) + 2 * pad + s // 4
        draw = _draw_vertical
    else:
        font = _font(style.font_path, s)
        w = max(math.ceil(font.getlength("".join(c.text for c in line))) for line in lines) + 2 * pad + s // 2
        h = math.ceil(s + (len(lines) - 1) * s * (1 + style.line_spacing)) + 2 * pad + s // 4
        draw = _draw_horizontal
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    if style.stroke is not None and style.stroke_px > 0:
        draw(style, lines, style.stroke, style.stroke, layer)  # outline pass (letters in outline colour)
    draw(style, lines, style.fill, None, layer)
    if style.rotation:
        layer = layer.rotate(style.rotation, resample=Image.Resampling.BICUBIC, expand=True)
    bbox = layer.getchannel("A").getbbox()
    if bbox is None:
        raise ValueError(f"nothing rendered for {text!r}")
    layer = layer.crop(bbox)
    info = {"n_lines": len(lines), "cells": len(cells), "longest_line": longest,
            "line_texts": ["".join(c.text for c in line) for line in lines]}
    return np.array(layer), info
