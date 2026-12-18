"""Layout cost of each system's English: length and the largest font that fits the bubble box.

A deterministic proxy for typesetting (not MIT's renderer): greedy word wrap with an average glyph
width of 0.55 em and line height 1.2 em inside 80% of the OpenMantra box (which covers the whole
bubble). Reports the median fitted font size (px on the 830x1170 page) and the share of bubbles that
would need a font below --small px. Run for any set of systems on dev, final316 or all.

  python -m scripts.translation.length_fit --systems sugoi hymt3_ctx --split final316
"""

from __future__ import annotations

import argparse
import statistics

from src.experiments.translation.items import DEV_BOOKS, final_target_ids, load_items
from src.experiments.translation.store import read_candidates


def fits(text, size, width, height):
    words = text.split()
    if not words:
        return True
    glyph, line_h = 0.55 * size, 1.2 * size
    lines, cur = 1, 0.0
    for w in words:
        wl = len(w) * glyph
        if wl > width:
            return False
        add = wl if cur == 0 else wl + glyph
        if cur + add > width:
            lines += 1
            cur = wl
        else:
            cur += add
    return lines * line_h <= height


def best_size(text, box, lo=6, hi=48):
    x0, y0, x1, y1 = box
    w, h = 0.8 * (x1 - x0), 0.8 * (y1 - y0)
    best = lo - 1
    for s in range(lo, hi + 1):
        if fits(text, s, w, h):
            best = s
        else:
            break
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--systems", nargs="+", required=True)
    parser.add_argument("--split", default="final316", choices=("dev", "final316", "all"))
    parser.add_argument("--small", type=int, default=12)
    args = parser.parse_args()
    items = load_items()
    if args.split == "dev":
        items = [it for it in items if it.book in DEV_BOOKS]
    elif args.split == "final316":
        keep = set(final_target_ids())
        items = [it for it in items if it.id in keep]
    print(f"{'system':22s} {'chars':>6s} {'xSugoi':>7s} {'font':>5s} {'<' + str(args.small) + 'px':>6s}")
    base = read_candidates("sugoi")
    base_len = sum(len(base[it.id]["text"] or "") for it in items)
    for s in ["reference"] + args.systems:
        if s == "reference":
            texts = {it.id: " ".join(it.en.split()) for it in items}
        else:
            rows = read_candidates(s)
            texts = {it.id: rows[it.id]["text"] or "" for it in items}
        sizes = [best_size(texts[it.id], it.box) for it in items]
        chars = sum(len(texts[it.id]) for it in items)
        small = sum(sz < args.small for sz in sizes) / len(sizes)
        print(f"{s:22s} {chars / len(items):6.1f} {chars / base_len:7.2f} {statistics.median(sizes):5.0f} "
              f"{100 * small:5.1f}%")


if __name__ == "__main__":
    main()
