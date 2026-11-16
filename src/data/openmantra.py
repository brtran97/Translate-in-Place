"""Load OpenMantra (Hinami et al., AAAI 2021; CC BY-NC 4.0).

Layout: <root>/annotation.json, <root>/images/<book>/ja/NNN.jpg.
Bubbles are listed in reading order, each with a box and ja/en/zh text.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Bubble:
    xmin: int
    ymin: int
    xmax: int
    ymax: int
    text_ja: str
    text_en: str
    text_zh: str = ""


@dataclass(frozen=True)
class OpenMantraPage:
    book: str
    index: int
    image_path: str
    bubbles: list[Bubble] = field(default_factory=list)  # in reading order


def load_openmantra(root: str | Path) -> list[OpenMantraPage]:
    root = Path(root)
    ann_path = root / "annotation.json"
    if not ann_path.exists():
        raise FileNotFoundError(
            f"No annotation.json under {root}. Clone it with: "
            "git clone https://github.com/mantra-inc/open-mantra-dataset.git data/openmantra")
    pages = []
    for book in json.loads(ann_path.read_text(encoding="utf-8")):
        for p in book["pages"]:
            bubbles = [Bubble(xmin=t["x"], ymin=t["y"], xmax=t["x"] + t["w"], ymax=t["y"] + t["h"],
                              text_ja=t["text_ja"], text_en=t["text_en"], text_zh=t.get("text_zh", ""))
                       for t in p["text"]]
            pages.append(OpenMantraPage(book=book["book_title"], index=int(p["page_index"]),
                                        image_path=str(root / p["image_paths"]["ja"]), bubbles=bubbles))
    return pages
