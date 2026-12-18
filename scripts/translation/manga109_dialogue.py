"""Extract Manga109 speech text in approximate reading order, as unlabelled Japanese dialogue for distillation.

Reading order heuristic (Manga109 pages are two-page spreads): right page before left page; within a
page, panels (frames) sorted top-to-bottom by row, right-to-left within a row; texts inside a panel
right-to-left, then top-to-bottom. Texts outside every panel are attached to the nearest panel.
Reads the annotations straight from the release zip; writes data/manga109_dialogue.jsonl (gitignored),
one line per text box: {"book", "page", "order", "ja", "bbox"}.
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ZIP = ROOT.parents[1] / "Northeastern" / "CS 7150 Deep Learning" / "Project" / "Manga109_released_2026_05_21.zip"


def boxes(page, tag):
    out = []
    for el in page.findall(tag):
        x0, y0, x1, y1 = (int(el.get(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        out.append({"bbox": (x0, y0, x1, y1), "text": (el.text or "").strip()})
    return out


def order_page(width, frames, texts):
    half = width / 2

    def side(b):  # 0 = right page (read first)
        return 0 if (b[0] + b[2]) / 2 >= half else 1

    def frame_key(f):
        x0, y0, x1, y1 = f["bbox"]
        return (side(f["bbox"]), round(y0 / 120), -x1)

    frames = sorted(frames, key=frame_key)

    def owner(t):
        cx, cy = (t["bbox"][0] + t["bbox"][2]) / 2, (t["bbox"][1] + t["bbox"][3]) / 2
        best, dist = None, None
        for i, f in enumerate(frames):
            x0, y0, x1, y1 = f["bbox"]
            dx = max(x0 - cx, 0, cx - x1)
            dy = max(y0 - cy, 0, cy - y1)
            d = dx * dx + dy * dy
            if dist is None or d < dist:
                best, dist = i, d
        return best if best is not None else 0

    def text_key(t):
        x0, y0, x1, y1 = t["bbox"]
        return (owner(t) if frames else side(t["bbox"]), -x1, y0)

    return sorted(texts, key=text_key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "manga109_dialogue.jsonl")
    args = parser.parse_args()
    z = zipfile.ZipFile(args.zip)
    names = sorted(n for n in z.namelist() if "/annotations/" in n and n.endswith(".xml"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with args.out.open("w", encoding="utf-8") as f:
        for name in names:
            root = ET.fromstring(z.read(name))
            book = root.get("title")
            for page in root.iter("page"):
                ordered = order_page(int(page.get("width")), boxes(page, "frame"), boxes(page, "text"))
                for k, t in enumerate(ordered):
                    if not t["text"]:
                        continue
                    f.write(json.dumps({"book": book, "page": int(page.get("index")), "order": k,
                                        "ja": t["text"].replace("\n", ""), "bbox": t["bbox"]},
                                       ensure_ascii=False) + "\n")
                    n += 1
    print(f"{n} text boxes from {len(names)} books -> {args.out}")


if __name__ == "__main__":
    main()
