"""Residual-text score for real pages (Exp. 1 stage 1, step 4).

The scoring unit is a region of the *input* page: a comic-text-detector block that the inpainter
was asked to clean. Each region is read on the same crop (block box + the OCR pad) on the input and
on every output, so every condition is scored on identical pixels.

On an output, manga-ocr reads characters into almost any crop, even a clean bubble, so a region only
counts if the detector finds text there again (the gate): an output block covering at least
`overlap` of the smaller box, or enough raw text-mask pixels inside the box. The raw-pixel count is
kept for every region, gated or not, so marks that aren't characters stay visible. The input is not
gated: each input region is a detector block and would always pass.

Characters are counted after NFKC: letters and digits (Unicode L*, N*) are the headline count,
punctuation and symbols (P*, S*: …, ！, ？, ・) a separate one (decided 2026-12-09). Everything else
(spaces, control and combining marks) is ignored.

Plan: plans/2026-12-09-residual-text-runner.md (local); decisions in docs/decision_log.md.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from src.pipeline.types import TextRegion

Box = tuple[int, int, int, int]


def count_chars(text: str) -> tuple[int, int]:
    """(letters and digits, punctuation and symbols) in `text` after NFKC normalization."""
    letters = punct = 0
    for ch in unicodedata.normalize("NFKC", text or ""):
        cat = unicodedata.category(ch)[0]
        if cat in "LN":
            letters += 1
        elif cat in "PS":
            punct += 1
    return letters, punct


def _area(b: Box) -> int:
    return max(1, (b[2] - b[0]) * (b[3] - b[1]))


def overlaps(box: Box, other: Box, thresh: float = 0.5) -> bool:
    """True if the intersection covers at least `thresh` of the smaller box (the gt_recall rule)."""
    inter = max(0, min(box[2], other[2]) - max(box[0], other[0])) * max(0, min(box[3], other[3]) - max(box[1], other[1]))
    return inter >= thresh * min(_area(box), _area(other))


def raw_px(raw: np.ndarray, box: Box, level: int) -> int:
    """Raw text-mask pixels above `level` inside `box`."""
    x0, y0, x1, y1 = box
    return int((raw[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] > level).sum())


@dataclass(frozen=True)
class Gate:
    overlap: float = 0.5        # an output block must cover this share of the smaller box...
    raw_level: int = 127        # ...or the raw mask (uint8 0-255) above this level...
    min_raw_px: int = 20        # ...must have at least this many pixels in the box (set on train pages, 2026-12-09)
    min_raw_frac: float | None = None  # and, if set, at least this share of the box area

    @classmethod
    def from_cfg(cls, cfg: dict | None) -> "Gate":
        cfg = dict(cfg or {})
        unknown = set(cfg) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown gate settings {sorted(unknown)}")
        g = cls(**cfg)
        if not 0 < g.overlap <= 1 or g.min_raw_px < 1 or not 0 <= g.raw_level < 255:
            raise ValueError(f"bad gate settings {g}")
        if g.min_raw_frac is not None and not 0 < g.min_raw_frac <= 1:
            raise ValueError(f"gate.min_raw_frac must be in (0, 1], got {g.min_raw_frac}")
        return g

    def raw_threshold(self, box: Box) -> float:
        t = float(self.min_raw_px)
        if self.min_raw_frac is not None:
            t = max(t, self.min_raw_frac * _area(box))
        return t

    def passes(self, box: Box, overlap_hit: bool, n_raw: int) -> bool:
        return overlap_hit or n_raw >= self.raw_threshold(box)


def read_texts(ocr, img: np.ndarray, boxes: Sequence[Box]) -> list[str]:
    """OCR each box on `img` through the pipeline's OCR interface (same crop and pad as the pipeline)."""
    regions = [TextRegion(bbox=tuple(int(v) for v in b)) for b in boxes]
    if regions:
        ocr.read(img, regions)
    return [r.text_ja for r in regions]


def score_input(boxes: Sequence[Box], texts: Sequence[str], raw_in: np.ndarray, level: int) -> list[dict]:
    """Per input region: letters_in, punct_in, raw_px_in (no gate on the input)."""
    out = []
    for b, t in zip(boxes, texts, strict=True):
        letters, punct = count_chars(t)
        out.append({"letters_in": letters, "punct_in": punct, "raw_px_in": raw_px(raw_in, b, level)})
    return out


def score_output(boxes: Sequence[Box], texts: Sequence[str], out_blocks: Sequence[Box], raw_out: np.ndarray,
                 gate: Gate, scores_in: Sequence[dict] | None = None) -> list[dict]:
    """Per input region on one output page. `texts` is the OCR of every region's crop on the output,
    gated or not, so the gate can be studied (or changed) later without rerunning.

    ocr_*: what manga-ocr read, ungated. *_out_uncapped: the gated counts. letters_out / punct_out: the
    score, the gated counts capped at the region's own input counts (decided 2026-12-09): manga-ocr can
    read a whole invented sentence from a few leftover dots, and a region can't keep more text than it
    had. Without `scores_in` nothing is capped."""
    if scores_in is not None and len(scores_in) != len(boxes):
        raise ValueError(f"{len(scores_in)} input scores for {len(boxes)} regions")
    out = []
    for i, (b, t) in enumerate(zip(boxes, texts, strict=True)):
        hit = any(overlaps(b, o, gate.overlap) for o in out_blocks)
        n_raw = raw_px(raw_out, b, gate.raw_level)
        gated = gate.passes(b, hit, n_raw)
        letters, punct = count_chars(t)
        gl, gp = (letters, punct) if gated else (0, 0)
        cl, cp = (gl, gp) if scores_in is None else (min(gl, scores_in[i]["letters_in"]), min(gp, scores_in[i]["punct_in"]))
        out.append({"overlap_out": int(hit), "raw_px_out": n_raw, "gated_out": int(gated),
                    "ocr_letters_out": letters, "ocr_punct_out": punct,
                    "letters_out_uncapped": gl, "punct_out_uncapped": gp, "letters_out": cl, "punct_out": cp})
    return out
