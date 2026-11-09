"""Generate a mock Manga109 dataset with the real directory layout and XML schema.

A stand-in for Manga109 until the academic license arrives, and a CPU test fixture
afterwards. Images are procedural (panels, strokes, screentone-like fills, glyph-like
marks inside text boxes), so they contain no copyrighted content.

Layout written (matches Manga109):
    <out>/books.txt
    <out>/annotations/<title>.xml
    <out>/images/<title>/000.jpg, 001.jpg, ...

Usage:
    python -m src.data.mock_manga109 --out data/manga109_mock --n-books 6 --pages 4 --seed 0
"""

from __future__ import annotations

import argparse
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# Real Manga109 pages are two-page spreads of about 1654x1170.
DEFAULT_WIDTH = 1654
DEFAULT_HEIGHT = 1170
JP_CHARS = "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん。、！？ー"


def _rand_box(rng: random.Random, x0: int, y0: int, x1: int, y1: int,
              min_w: int, max_w: int, min_h: int, max_h: int) -> tuple[int, int, int, int]:
    """Random box (xmin, ymin, xmax, ymax) inside the region [x0, x1) x [y0, y1)."""
    w = rng.randint(min(min_w, x1 - x0 - 1), min(max_w, x1 - x0 - 1))
    h = rng.randint(min(min_h, y1 - y0 - 1), min(max_h, y1 - y0 - 1))
    xmin = rng.randint(x0, x1 - w - 1)
    ymin = rng.randint(y0, y1 - h - 1)
    return xmin, ymin, xmin + w, ymin + h


def _make_panels(rng: random.Random, width: int, height: int, gutter: int) -> list[tuple[int, int, int, int]]:
    """Split the page into a grid of panels with random row heights."""
    n_rows = rng.randint(2, 3)
    n_cols = 2
    # Evenly spaced rows, each cut jittered by up to 15% of a row so panels never collapse.
    row_h = height / n_rows
    cuts = [int(r * row_h + rng.uniform(-0.15, 0.15) * row_h) for r in range(1, n_rows)]
    row_edges = [0, *cuts, height]
    panels = []
    for r in range(n_rows):
        for c in range(n_cols):
            x0 = c * width // n_cols + gutter
            x1 = (c + 1) * width // n_cols - gutter
            y0 = row_edges[r] + gutter
            y1 = row_edges[r + 1] - gutter
            panels.append((x0, y0, x1, y1))
    return panels


def _draw_screentone(img: np.ndarray, box: tuple[int, int, int, int], period: int) -> None:
    """Fill a box with a regular dot pattern to mimic screentone."""
    xmin, ymin, xmax, ymax = box
    region = img[ymin:ymax, xmin:xmax]
    yy, xx = np.mgrid[0:region.shape[0], 0:region.shape[1]]
    dots = ((xx % period) < period // 2) & ((yy % period) < period // 2)
    region[dots] = 90


def _draw_vertical_text(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], rng: random.Random) -> None:
    """Draw glyph-like black marks in vertical columns, right to left."""
    xmin, ymin, xmax, ymax = box
    glyph = max(6, min(22, (xmax - xmin) // 2))
    x = xmax - glyph
    while x >= xmin:
        y = ymin + 2
        while y + glyph <= ymax:
            if rng.random() < 0.85:
                gx0, gy0 = x + 2, y + 2
                gx1, gy1 = x + glyph - 2, y + glyph - 2
                for _ in range(rng.randint(2, 4)):
                    draw.line([(rng.randint(gx0, gx1), rng.randint(gy0, gy1)),
                               (rng.randint(gx0, gx1), rng.randint(gy0, gy1))], fill=0, width=2)
            y += glyph + 2
        x -= glyph + 4


def make_page(rng: random.Random, width: int, height: int) -> tuple[Image.Image, dict]:
    """Render one mock page and return (image, annotations).

    Annotations use the same keys as the XML attributes: lists of dicts for
    'frame', 'text', 'face', 'body', each with xmin/ymin/xmax/ymax (+ 'text' string).
    """
    img = np.full((height, width), 255, dtype=np.uint8)
    gutter = max(4, width // 100)
    panels = _make_panels(rng, width, height, gutter)

    # Screentone fill in some panels (drawn before outlines and text)
    for p in panels:
        if rng.random() < 0.4:
            _draw_screentone(img, _rand_box(rng, *p, 40, 400, 40, 300), period=rng.choice([4, 6, 8]))

    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)
    ann = {"frame": [], "text": [], "face": [], "body": []}

    for p in panels:
        x0, y0, x1, y1 = p
        draw.rectangle(p, outline=0, width=3)
        ann["frame"].append(dict(xmin=x0, ymin=y0, xmax=x1, ymax=y1))

        # Line-art strokes
        for _ in range(rng.randint(5, 15)):
            draw.line([(rng.randint(x0, x1), rng.randint(y0, y1)),
                       (rng.randint(x0, x1), rng.randint(y0, y1))], fill=0, width=rng.randint(1, 3))

        # Character face/body boxes (annotation only, drawn as a rough ellipse)
        if rng.random() < 0.6:
            body = _rand_box(rng, x0, y0, x1, y1, 60, 200, 100, 300)
            bx0, by0, bx1, by1 = body
            face = (bx0, by0, bx0 + (bx1 - bx0) // 2 + 1, by0 + (by1 - by0) // 3 + 1)
            draw.ellipse(face, outline=0, width=2)
            ann["body"].append(dict(zip(("xmin", "ymin", "xmax", "ymax"), body)))
            ann["face"].append(dict(zip(("xmin", "ymin", "xmax", "ymax"), face)))

        # Speech bubbles with vertical text: white ellipse, text box inside it
        for _ in range(rng.randint(0, 2)):
            tb = _rand_box(rng, x0 + 20, y0 + 20, x1 - 20, y1 - 20, 25, 90, 60, 220)
            txmin, tymin, txmax, tymax = tb
            pad = 14
            draw.ellipse((txmin - pad, tymin - pad, txmax + pad, tymax + pad), fill=255, outline=0, width=2)
            _draw_vertical_text(draw, tb, rng)
            text = "".join(rng.choice(JP_CHARS) for _ in range(rng.randint(3, 16)))
            ann["text"].append(dict(xmin=txmin, ymin=tymin, xmax=txmax, ymax=tymax, text=text))

    return pil.convert("RGB"), ann


def write_book(out: Path, title: str, n_pages: int, rng: random.Random,
               width: int, height: int, id_counter: list[int]) -> None:
    """Write images/<title>/*.jpg and annotations/<title>.xml for one mock book."""
    img_dir = out / "images" / title
    img_dir.mkdir(parents=True, exist_ok=True)

    def next_id() -> str:
        id_counter[0] += 1
        return f"{id_counter[0]:08x}"  # Manga109 uses 8-digit hex ids

    book_el = ET.Element("book", title=title)
    chars_el = ET.SubElement(book_el, "characters")
    char_ids = [next_id() for _ in range(2)]
    for i, cid in enumerate(char_ids):
        ET.SubElement(chars_el, "character", id=cid, name=f"Character{i}")
    pages_el = ET.SubElement(book_el, "pages")

    for index in range(n_pages):
        img, ann = make_page(rng, width, height)
        img.save(img_dir / f"{index:03d}.jpg", quality=92)
        page_el = ET.SubElement(pages_el, "page", index=str(index), width=str(width), height=str(height))
        # Element order mirrors Manga109: frames, then faces/bodies, then text.
        for tag in ("frame", "face", "body", "text"):
            for a in ann[tag]:
                attrs = {"id": next_id(), **{k: str(a[k]) for k in ("xmin", "ymin", "xmax", "ymax")}}
                if tag in ("face", "body"):
                    attrs["character"] = rng.choice(char_ids)
                el = ET.SubElement(page_el, tag, **attrs)
                if tag == "text":
                    el.text = a["text"]

    ET.indent(book_el)
    (out / "annotations").mkdir(parents=True, exist_ok=True)
    ET.ElementTree(book_el).write(out / "annotations" / f"{title}.xml", encoding="utf-8", xml_declaration=True)


def generate(out: str | Path, n_books: int = 6, n_pages: int = 4, seed: int = 0,
             width: int = DEFAULT_WIDTH, height: int = DEFAULT_HEIGHT) -> list[str]:
    """Generate a mock Manga109 dataset at `out`. Returns the list of book titles."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    titles = [f"MockBook{i:02d}" for i in range(n_books)]
    id_counter = [0]
    for title in titles:
        write_book(out, title, n_pages, rng, width, height, id_counter)
    (out / "books.txt").write_text("".join(t + "\n" for t in titles), encoding="utf-8")
    return titles


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/manga109_mock", help="output root directory")
    ap.add_argument("--n-books", type=int, default=6)
    ap.add_argument("--pages", type=int, default=4, help="pages per book")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    ap.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    args = ap.parse_args()
    titles = generate(args.out, args.n_books, args.pages, args.seed, args.width, args.height)
    print(f"Wrote {len(titles)} books x {args.pages} pages to {args.out} (seed={args.seed})")


if __name__ == "__main__":
    main()
