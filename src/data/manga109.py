"""Load Manga109 pages and text-box annotations.

Wraps `manga109api.Parser` with typed dataclasses plus the helpers the synthetic
data generator needs: a keep-out mask around text boxes and a by-title split.

Works unchanged on the real dataset or the mock one (src/data/mock_manga109.py).

Usage:
    python -m src.data.manga109 --root data/manga109_mock --debug
"""

from __future__ import annotations

import argparse
import random
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import manga109api
import numpy as np


@dataclass(frozen=True)
class Box:
    """Axis-aligned box in pixel coordinates (xmax/ymax exclusive, as in Manga109)."""
    id: str
    xmin: int
    ymin: int
    xmax: int
    ymax: int

    @property
    def width(self) -> int:
        return self.xmax - self.xmin

    @property
    def height(self) -> int:
        return self.ymax - self.ymin


@dataclass(frozen=True)
class TextBox(Box):
    text: str = ""


@dataclass(frozen=True)
class Page:
    book: str
    index: int
    width: int
    height: int
    image_path: str
    text_boxes: list[TextBox] = field(default_factory=list)
    frames: list[Box] = field(default_factory=list)


def _box_kwargs(d: dict, width: int, height: int) -> dict:
    # manga109api keeps ids like "00000003" as strings; force str for consistency.
    # A few real annotations sit 1-3 px outside the page (e.g. ymin=-1), so clip to the page.
    return dict(id=str(d["@id"]),
                xmin=min(max(int(d["@xmin"]), 0), width), ymin=min(max(int(d["@ymin"]), 0), height),
                xmax=min(max(int(d["@xmax"]), 0), width), ymax=min(max(int(d["@ymax"]), 0), height))


class Manga109:
    """Manga109 dataset reader. `root` contains books.txt, annotations/, images/."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        if not (self.root / "books.txt").exists():
            raise FileNotFoundError(
                f"No books.txt under {self.root}. Point --root at the Manga109 root, or generate a "
                "mock with: python -m src.data.mock_manga109 --out data/manga109_mock")
        self._parser = manga109api.Parser(root_dir=str(self.root))

    def books(self) -> list[str]:
        return list(self._parser.books)

    def pages(self, book: str, skip_missing_images: bool = True) -> list[Page]:
        """Pages of one book, in order.

        In the real release, each book's XML lists one more page than its images/ folder
        holds (17 pages in total). With `skip_missing_images` (default) those are dropped.
        """
        ann = self._parser.get_annotation(book=book)
        pages = []
        for p in ann["page"]:
            index = int(p["@index"])
            image_path = self._parser.img_path(book=book, index=index)
            if skip_missing_images and not Path(image_path).exists():
                continue
            w, h = int(p["@width"]), int(p["@height"])
            pages.append(Page(
                book=book,
                index=index,
                width=w,
                height=h,
                image_path=image_path,
                text_boxes=[TextBox(**_box_kwargs(t, w, h), text=t.get("#text", ""))
                            for t in p.get("text", [])],
                frames=[Box(**_box_kwargs(f, w, h)) for f in p.get("frame", [])],
            ))
        return pages

    def iter_pages(self, books: Iterable[str] | None = None) -> Iterator[Page]:
        for book in (self.books() if books is None else books):
            yield from self.pages(book)

    @staticmethod
    def load_image(page: Page) -> np.ndarray:
        """Return the page image as an RGB uint8 array of shape (H, W, 3)."""
        img = cv2.imread(page.image_path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(page.image_path)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_coo_polygons(root: str | Path, book: str) -> dict[int, list[np.ndarray]]:
    """Onomatopoeia outlines from the COO annotations (annotations_COO/<book>.xml).

    Returns {page index: [polygon as int32 array of shape (N, 2)], ...}. Empty if the
    book has no COO file. Sound effects are not in the regular `text` annotations.
    """
    import xml.etree.ElementTree as ET
    path = Path(root) / "annotations_COO" / f"{book}.xml"
    if not path.exists():
        return {}
    out: dict[int, list[np.ndarray]] = {}
    for page in ET.parse(path).getroot().iter("page"):
        polys = []
        for el in page.iter("onomatopoeia"):
            pts, i = [], 0
            while f"x{i}" in el.attrib:
                pts.append((int(el.attrib[f"x{i}"]), int(el.attrib[f"y{i}"])))
                i += 1
            if len(pts) >= 3:
                polys.append(np.array(pts, dtype=np.int32))
        out[int(page.attrib["index"])] = polys
    return out


def keepout_mask(page: Page, margin: int = 16) -> np.ndarray:
    """uint8 (H, W) mask, 255 inside every text box expanded by `margin` px, clipped to the page.

    Synthetic crops must not overlap this region so they contain no real text.
    """
    mask = np.zeros((page.height, page.width), dtype=np.uint8)
    for b in page.text_boxes:
        x0, y0 = max(0, b.xmin - margin), max(0, b.ymin - margin)
        x1, y1 = min(page.width, b.xmax + margin), min(page.height, b.ymax + margin)
        mask[y0:y1, x0:x1] = 255
    return mask


def split_books(books: Sequence[str], ratios: Sequence[float] = (0.8, 0.1, 0.1),
                seed: int = 0) -> dict[str, list[str]]:
    """Deterministic train/val/test split by manga title (never by page or patch).

    Every split with a nonzero ratio gets at least one book when there are enough books.
    """
    if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"ratios must be 3 values summing to 1, got {ratios}")
    shuffled = sorted(books)  # sort first so the result doesn't depend on input order
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_val = round(n * ratios[1])
    n_test = round(n * ratios[2])
    if n >= 3:
        n_val = max(n_val, 1 if ratios[1] > 0 else 0)
        n_test = max(n_test, 1 if ratios[2] > 0 else 0)
    n_train = n - n_val - n_test
    return {
        "train": sorted(shuffled[:n_train]),
        "val": sorted(shuffled[n_train:n_train + n_val]),
        "test": sorted(shuffled[n_train + n_val:]),
    }


def draw_boxes(img: np.ndarray, page: Page, margin: int = 16) -> np.ndarray:
    """Visualization: frames in blue, text boxes in red, keep-out region tinted."""
    vis = img.copy()
    keep = keepout_mask(page, margin) > 0
    vis[keep] = (0.6 * vis[keep] + 0.4 * np.array([255, 200, 0])).astype(np.uint8)
    for f in page.frames:
        cv2.rectangle(vis, (f.xmin, f.ymin), (f.xmax - 1, f.ymax - 1), (0, 0, 255), 2)
    for t in page.text_boxes:
        cv2.rectangle(vis, (t.xmin, t.ymin), (t.xmax - 1, t.ymax - 1), (255, 0, 0), 2)
    return vis


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/manga109_mock", help="Manga109 root directory")
    ap.add_argument("--margin", type=int, default=16, help="keep-out margin in px")
    ap.add_argument("--seed", type=int, default=0, help="split seed")
    ap.add_argument("--debug", action="store_true",
                    help="save a few annotated pages to --debug-out for visual inspection")
    ap.add_argument("--debug-out", default="results/debug/manga109")
    ap.add_argument("--debug-n", type=int, default=4, help="number of pages to visualize")
    args = ap.parse_args()

    ds = Manga109(args.root)
    books = ds.books()
    n_pages = n_text = 0
    for page in ds.iter_pages():
        n_pages += 1
        n_text += len(page.text_boxes)
    print(f"root={args.root}  books={len(books)}  pages={n_pages}  text_boxes={n_text}")
    for name, titles in split_books(books, seed=args.seed).items():
        print(f"  {name:5s}: {len(titles)} books")

    if args.debug:
        out = Path(args.debug_out)
        out.mkdir(parents=True, exist_ok=True)
        for i, page in enumerate(ds.iter_pages()):
            if i >= args.debug_n:
                break
            vis = draw_boxes(ds.load_image(page), page, args.margin)
            path = out / f"{page.book}_{page.index:03d}.jpg"
            cv2.imwrite(str(path), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
            print(f"  wrote {path}")


if __name__ == "__main__":
    main()
