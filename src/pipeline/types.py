"""Shared data types for pipeline stages."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class TextRegion:
    """One detected text block, filled in stage by stage.

    bbox is (xmin, ymin, xmax, ymax) in page pixels, xmax/ymax exclusive.
    """
    bbox: tuple[int, int, int, int]
    vertical: bool = True
    lines: list[list[list[int]]] = field(default_factory=list)  # text-line polygons [[x, y], ...]
    language: str = "unknown"
    font_size: float = 0.0          # detector's estimate of the source glyph size (px)
    order: int = -1                 # reading-order index, set by order.reading_order
    text_ja: str = ""
    text_en: str = ""
    is_sfx: bool = False            # overlaps an annotated onomatopoeia (Manga109 COO)
    typeset_size: int | None = None  # font size the typesetter used, None if not drawn

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["bbox"] = list(self.bbox)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TextRegion":
        d = dict(d)
        d["bbox"] = tuple(int(v) for v in d["bbox"])
        return cls(**d)
