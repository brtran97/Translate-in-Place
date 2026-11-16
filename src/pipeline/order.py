"""Heuristic manga reading order: top-to-bottom rows, right-to-left within a row.

Good enough for the demo. Experiment 2 uses OpenMantra's ground-truth order instead.
"""

from __future__ import annotations

from collections.abc import Sequence

from src.pipeline.types import TextRegion


def reading_order(regions: Sequence[TextRegion], overlap: float = 0.5) -> list[TextRegion]:
    """Return regions sorted in reading order, with `.order` set to 0, 1, 2, ...

    Regions are grouped into horizontal bands: a region joins the current band when its
    vertical overlap with the band is at least `overlap` of the shorter of the two heights.
    Bands are read top to bottom; inside a band, by right edge, right to left.
    """
    remaining = sorted(regions, key=lambda r: r.bbox[1])
    bands: list[list[TextRegion]] = []
    band_y0 = band_y1 = 0
    for r in remaining:
        y0, y1 = r.bbox[1], r.bbox[3]
        if bands:
            inter = min(band_y1, y1) - max(band_y0, y0)
            if inter >= overlap * min(band_y1 - band_y0, y1 - y0):
                bands[-1].append(r)
                band_y0, band_y1 = min(band_y0, y0), max(band_y1, y1)
                continue
        bands.append([r])
        band_y0, band_y1 = y0, y1

    ordered = [r for band in bands for r in sorted(band, key=lambda r: -r.bbox[2])]
    for i, r in enumerate(ordered):
        r.order = i
    return ordered
