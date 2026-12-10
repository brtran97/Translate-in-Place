"""Generate synthetic text-removal samples from Manga109 (Exp. 1; plan 2026-12-04-synth-generator).

For each title of the chosen split:
  1. census: sample native crop windows clear of text boxes (+margin) and COO sound effects, not
     crossing the spine of the two-page spread; drop near-blank and colour ones; probe each with the
     background classifier to see which background types it can host
  2. quotas: spread the per-type totals over titles (water-filling, capped per title); quotas
     count windows (crops)
  3. generation: walk the census windows in seeded order; reject windows where comic-text-detector
     finds unannotated text; render one text block (in a drawn bubble for white_bubble, straight
     onto art of the wanted type otherwise); degrade the text (src/data/synth/degrade.py); write the
     sample atomically (hidden temp folder, then rename). With variants_per_window K > 1 (train
     split), each accepted window gets K text renderings, ids <window id>v0..v<K-1>, meta "variant";
     K = 1 writes neither, so earlier splits regenerate unchanged

Each title uses its own RNG seeded from (seed, split, title), so a title's samples don't depend
on which other titles are generated or in what order. The output root also gets config.yaml
(the config as run, font SHA-256s, git commit, quotas, shortfall), census.json and manifest.csv.

Usage:
    python -m src.data.synth.generate --config configs/data/synth_test.yaml
    python -m src.data.synth.generate --config configs/data/synth_test.yaml --debug   # ~20 samples, CPU
    python -m src.data.synth.generate --config configs/data/synth_val.yaml
    python -m src.data.synth.generate --config configs/data/synth_train.yaml   # 3 variants per window
    python -m src.data.synth.generate --config configs/data/synth_train.yaml --debug --books A B C
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import zlib
from collections import Counter
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.data.background import check_params, classify
from src.data.manga109 import Manga109, Page, keepout_mask, load_coo_polygons, split_books
from src.data.synth.bubble import draw_bubble, make_bubble
from src.data.synth.degrade import make_input
from src.data.synth.io import BACKGROUNDS, Sample, save_sample
from src.data.synth.text_render import TextStyle, font_cmap, normalize, render_block, usable
from src.eval.image_metrics import eval_region

SPLITS = ("train", "val", "test")
ART_TYPES = ("screentone", "line_art", "dark_fill")
MANIFEST_FIELDS = ("sample_id", "background", "book", "page", "x", "y", "font", "font_px", "vertical",
                   "style", "bubble", "text_px", "box_px", "blur_sigma", "jpeg_quality", "text")


# ---------------------------------------------------------------- helpers

def title_rng(seed: int, split: str, title: str) -> np.random.Generator:
    return np.random.default_rng([seed, SPLITS.index(split), zlib.crc32(title.encode("utf-8"))])


def safe_name(title: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "", title)


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str | None:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def occupancy(page: Page, coo: list[np.ndarray], margin: int) -> np.ndarray:
    """uint8 HxW, 255 where a crop must not go: text boxes and COO polygons, grown by `margin`."""
    occ = keepout_mask(page, margin)
    if coo:
        sfx = np.zeros_like(occ)
        cv2.fillPoly(sfx, coo, 255)
        if margin > 0:
            sfx = cv2.dilate(sfx, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))
        occ |= sfx
    return occ


def disjoint_count(wins: np.ndarray, size: int, cap: int = 4) -> int:
    """How many non-overlapping windows a greedy pass picks from `wins` (top-left corners), up to
    cap: what one page can supply at most."""
    got: list[tuple[int, int, int, int]] = []
    for x, y in wins:
        w = (int(x), int(y), int(x) + size, int(y) + size)
        if not any(_overlap(w, g) for g in got):
            got.append(w)
            if len(got) == cap:
                break
    return len(got)


def free_windows(occ: np.ndarray, size: int, stride: int = 8) -> np.ndarray:
    """(N, 2) array of top-left (x, y) of size x size windows with no occupied pixel, on a
    `stride` grid, not crossing the vertical centre line (the spine of a two-page spread)."""
    h, w = occ.shape
    if h < size or w < size:
        return np.zeros((0, 2), int)
    ii = np.pad((occ > 0).astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    s = ii[size:, size:] - ii[:-size, size:] - ii[size:, :-size] + ii[:-size, :-size]
    free = s[::stride, ::stride] == 0
    ys, xs = np.nonzero(free)
    xs, ys = xs * stride, ys * stride
    mid = w // 2
    ok = (xs + size <= mid) | (xs >= mid)
    return np.stack([xs[ok], ys[ok]], 1)


def ink_frac(crop: np.ndarray, level: int) -> float:
    return float((cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) < level).mean())


def colour_frac(crop: np.ndarray, sat: int = 40) -> float:
    """Share of clearly coloured pixels. Manga109's black-and-white pages are exactly neutral
    (0 here); its colour pages (covers, front matter) are out of domain."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    return float(((hsv[..., 1] > sat) & (hsv[..., 2] > 40)).mean())


def _overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0, w) * max(0, h)


def _uniform(rng: np.random.Generator, lo_hi) -> float:
    return float(rng.uniform(lo_hi[0], lo_hi[1]))


def _choice(rng: np.random.Generator, items: list[dict]) -> dict:
    p = np.array([it["p"] for it in items], float)
    return items[int(rng.choice(len(items), p=p / p.sum()))]


# ---------------------------------------------------------------- text pool

def text_pool(ds: Manga109, books: list[str], cmaps: list[frozenset[int]], cfg: dict) -> list[str]:
    """Normalized transcriptions of `books` that every font can render, in a fixed order."""
    out = []
    for b in sorted(books):
        for page in ds.pages(b):
            for t in page.text_boxes:
                s = normalize(t.text)
                if all(usable(s, cm, cfg["min_len"], cfg["max_len"]) for cm in cmaps):
                    out.append(s)
    return out


# ---------------------------------------------------------------- census + quotas

def census_title(ds: Manga109, root: Path, book: str, cfg: dict, rng: np.random.Generator) -> list[dict]:
    """Candidate windows of one title, each with the background types it can host."""
    size = cfg["crop_px"]
    c = cfg["census"]
    f = cfg["filters"]
    coo = load_coo_polygons(root, book)
    pages = ds.pages(book)
    if c.get("max_pages_per_title"):
        idx = sorted(rng.choice(len(pages), min(len(pages), c["max_pages_per_title"]), replace=False))
        pages = [pages[i] for i in idx]
    pl = cfg["placement"]
    max_white = pl.get("max_white_frac", 1.0)
    cands = []
    for page in pages:
        occ = occupancy(page, coo.get(page.index, []), cfg["keepout_margin"])
        wins = free_windows(occ, size)
        if not len(wins):
            continue
        page_room = disjoint_count(wins, size, cap=cfg["max_crops_per_page"])
        img = None
        pick = rng.choice(len(wins), min(len(wins), c["windows_per_page"]), replace=False)
        for x, y in wins[np.sort(pick)]:
            if img is None:
                img = ds.load_image(page)
            crop = img[y:y + size, x:x + size]
            ink = ink_frac(crop, f["ink_level"])
            if ink < f["min_ink_frac"] or colour_frac(crop) > f["max_colour_frac"]:
                continue
            types = {"white_bubble"}
            frames = [(f.xmin - x, f.ymin - y, f.xmax - x, f.ymax - y) for f in page.frames]
            for _ in range(c["probes_per_window"]):
                pw = int(rng.integers(c["probe_px"][0], c["probe_px"][1] + 1))
                ph = int(rng.integers(c["probe_px"][0], c["probe_px"][1] + 1))
                px, py = int(rng.integers(0, size - pw + 1)), int(rng.integers(0, size - ph + 1))
                # the same cheap rules as placement (make_sample), so capacities aren't inflated
                if pl.get("no_frame_crossing", True) and crosses_frame((px, py, px + pw, py + ph), frames):
                    continue
                res = classify(crop[py:py + ph, px:px + pw], params=cfg.get("classifier"))
                if res.label in ART_TYPES and res.features["white_frac"] <= max_white:
                    types.add(res.label)
            cands.append({"page": page.index, "x": int(x), "y": int(y), "ink": round(ink, 4),
                          "page_room": page_room, "types": sorted(types)})
    return cands


def compute_quotas(census: dict[str, list[dict]], totals: dict[str, int], cfg: dict) -> dict[str, dict[str, int]]:
    """Spread each type's total over titles by water-filling: one sample at a time to the title
    with the fewest of that type that still has room. A page supplies min(page_room,
    max_crops_per_page) crops, page_room being how many disjoint free windows it has; times
    capacity_frac for losses the census can't see (detector, placement). Per (title, type) the cap
    is that supply over the pages that can host the type, and at most title_cap_factor x the even
    share; per title, all types together share the supply of all its feasible pages. Types take
    turns, one sample each per round (scarcest first), so when titles run out of pages every
    type gets an even share of what is left."""
    titles = sorted(census)
    quotas = {t: {bg: 0 for bg in totals} for t in titles}
    mc, cf = cfg["max_crops_per_page"], cfg["census"]["capacity_frac"]

    def supply(cands: list[dict]) -> int:
        room = {c["page"]: min(c.get("page_room", mc), mc) for c in cands}
        return math.floor(cf * sum(room.values()))

    joint = {t: supply(census[t]) for t in titles}
    caps = {}
    for bg, total in totals.items():
        cap_title = math.ceil(cfg["title_cap_factor"] * total / max(1, len(titles)))
        caps[bg] = {t: min(cap_title, supply([c for c in census[t] if bg in c["types"]])) for t in titles}
    order = sorted(totals, key=lambda bg: (sum(caps[bg].values()) / max(1, totals[bg]), BACKGROUNDS.index(bg)))
    progress = True
    while progress:
        progress = False
        for bg in order:
            if sum(quotas[t][bg] for t in titles) >= totals[bg]:
                continue
            open_ = [t for t in titles if quotas[t][bg] < caps[bg][t] and sum(quotas[t].values()) < joint[t]]
            if open_:
                t = min(open_, key=lambda t: (quotas[t][bg], t))
                quotas[t][bg] += 1
                progress = True
    return quotas


# ---------------------------------------------------------------- one sample

def quadrant_labels(region: np.ndarray, params: dict | None) -> list[str]:
    """Background labels of the region's four quadrants (top-left, top-right, bottom-left, bottom-right)."""
    h, w = region.shape[:2]
    out = []
    for ys in (slice(0, h // 2), slice(h // 2, h)):
        for xs in (slice(0, w // 2), slice(w // 2, w)):
            q = region[ys, xs]
            out.append(classify(q, params={**(params or {}), "min_valid_px": 1}).label if q.size else "none")
    return out


def crosses_frame(rect: tuple[int, int, int, int], frames: list[tuple[int, int, int, int]]) -> bool:
    """True if rect straddles the edge of any panel box (partly inside, partly outside it), or lies
    inside two boxes at once. Manga109 frames are bounding boxes, so slanted panels' boxes overlap
    and a slanted border runs through the overlap."""
    area = (rect[2] - rect[0]) * (rect[3] - rect[1])
    ov = [_overlap(rect, f) for f in frames]
    return any(0 < o < area for o in ov) or sum(o == area for o in ov) > 1


def make_sample(crop: np.ndarray, bg: str, rng: np.random.Generator, pool: list[str], cfg: dict,
                frames: list[tuple[int, int, int, int]] | None = None) -> tuple | None:
    """Try to build one sample of background type `bg` on `crop`. `frames` are the page's panel
    boxes in crop coordinates; art text regions may not cross their edges.
    Returns (input, target, mask_pixel, mask_box, meta) or None."""
    H, W = crop.shape[:2]
    tc, pl = cfg["text"], cfg["placement"]
    art_misses = 0
    for _ in range(tc["tries"]):
        text = pool[int(rng.integers(len(pool)))]
        font = _choice(rng, cfg["fonts"])
        px = int(round(math.exp(rng.uniform(math.log(tc["font_px"][0]), math.log(tc["font_px"][1])))))
        vertical = bool(rng.random() < tc["vertical_p"])
        if bg == "white_bubble":
            sty = {"name": "bubble_black", "fill": 0, "stroke": None}
            stroke_px, rotation = 0, 0.0
        else:
            sty = _choice(rng, [s for s in cfg["art_styles"] if bg not in s.get("not_on", [])])
            stroke_px = int(rng.integers(sty["stroke_px"][0], sty["stroke_px"][1] + 1)) if sty.get("stroke") is not None else 0
            r = cfg["rotation"]
            rotation = round(_uniform(rng, [-r["max_deg"], r["max_deg"]]), 1) if rng.random() < r["p"] else 0.0
        style = TextStyle(font_path=font["path"], font_px=px, fill=sty["fill"], stroke=sty.get("stroke"),
                          stroke_px=stroke_px, vertical=vertical,
                          max_per_col=int(rng.integers(tc["max_per_col"][0], tc["max_per_col"][1] + 1)),
                          letter_spacing=round(_uniform(rng, tc["letter_spacing"]), 3),
                          line_spacing=round(_uniform(rng, tc["line_spacing"]), 3), rotation=rotation)
        rgba, layout = render_block(text, style)
        lh, lw = rgba.shape[:2]
        if max(lw, lh) > tc["max_block_frac"] * min(H, W):
            continue
        alpha = rgba[..., 3] > 0
        bubble = None
        if bg == "white_bubble":
            bubble = make_bubble((H, W), (lw, lh), rng, {**cfg["bubble"], "font_px": px})
            if bubble is None:
                continue
            x, y = int(round(bubble.center[0] - lw / 2)), int(round(bubble.center[1] - lh / 2))
            inside = bubble.interior[y:y + lh, x:x + lw] > 0.99
            if x < 0 or y < 0 or x + lw > W or y + lh > H or (alpha & ~inside).any():
                continue
            target = draw_bubble(crop, bubble)
        else:
            m = pl["edge_margin_px"]
            if lw > W - 2 * m or lh > H - 2 * m:
                continue
            target, found = crop, None
            for _ in range(pl["tries"]):
                x = int(rng.integers(m, W - m - lw + 1))
                y = int(rng.integers(m, H - m - lh + 1))
                p = pl["region_pad_px"]
                rect = (max(0, x - p), max(0, y - p), min(W, x + lw + p), min(H, y + lh + p))
                # a region across a panel border mixes two drawings
                if frames and pl.get("no_frame_crossing", True) and crosses_frame(rect, frames):
                    continue
                region = crop[rect[1]:rect[3], rect[0]:rect[2]]
                res = classify(region, params=cfg.get("classifier"))
                if res.label != bg:
                    continue
                # mostly blank paper with a few lines is an easy fill, not a test of the type
                if res.features["white_frac"] > pl.get("max_white_frac", 1.0):
                    continue
                # plain black letters need a light background under their strokes
                if style.stroke is None and style.fill < 128:
                    under = cv2.cvtColor(crop[y:y + lh, x:x + lw], cv2.COLOR_RGB2GRAY)[alpha]
                    if under.mean() < pl["plain_min_gray"]:
                        continue
                # a mixed region would get one label for two backgrounds: most quadrants must agree
                quads = quadrant_labels(region, cfg.get("classifier"))
                if sum(q == bg for q in quads) < pl["min_quadrants_agree"]:
                    continue
                res.features["quadrants"] = quads
                found = (x, y, res)
                break
            if found is None:
                # no spot for this text block and style; a smaller block or another style may fit
                art_misses += 1
                if art_misses >= pl.get("art_text_tries", 4):
                    return None
                continue
            x, y, res = found
        mask_pixel = np.zeros((H, W), bool)
        mask_pixel[y:y + lh, x:x + lw] = alpha
        ys, xs = np.nonzero(mask_pixel)
        bp = cfg["mask_box_pad"]
        box = (max(0, int(xs.min()) - bp), max(0, int(ys.min()) - bp),
               min(W, int(xs.max()) + 1 + bp), min(H, int(ys.max()) + 1 + bp))
        mask_box = np.zeros((H, W), bool)
        mask_box[box[1]:box[3], box[0]:box[2]] = True
        if bg == "white_bubble":
            res = classify(target[box[1]:box[3], box[0]:box[2]], params=cfg.get("classifier"))
        region_e = eval_region(mask_pixel, mask_box, cfg["eval_dilate_px"])
        dg = cfg["degradation"]
        sigma = round(_uniform(rng, dg["blur_sigma"]), 3) if rng.random() < dg["blur_p"] else 0.0
        quality = int(rng.integers(dg["jpeg_quality"][0], dg["jpeg_quality"][1] + 1)) if rng.random() < dg["jpeg_p"] else None
        inp = make_input(target, rgba, (x, y), region_e, sigma, quality)
        meta = {
            "background": bg,
            "text": text,
            "font": {"file": Path(font["path"]).name, "sha256": font["sha256"][:12]},
            "font_px": px,
            "layout": {"vertical": vertical, **layout, "max_per_col": style.max_per_col,
                       "letter_spacing": style.letter_spacing, "line_spacing": style.line_spacing},
            "style": {"name": sty["name"], "fill": style.fill, "stroke": style.stroke,
                      "stroke_px": style.stroke_px, "rotation": style.rotation},
            "text_xy": [x, y], "text_wh": [lw, lh], "mask_box_xyxy": list(box),
            "bubble": bubble.meta() if bubble else None,
            "classifier": res.to_dict(),
            "degradation": {"mode": "text_only_block_pasteback", "blur_sigma": sigma, "jpeg_quality": quality},
        }
        return inp, target, mask_pixel, mask_box, meta
    return None


# ---------------------------------------------------------------- per title

class PageDetector:
    """comic-text-detector on whole pages, cached per page. A window is clear if no detected box
    overlaps it by min_overlap_px and the raw text mask covers fewer than max_mask_px of it (the raw
    mask also catches stylized titles, handwriting and sound effects that get no box)."""

    def __init__(self, dcfg: dict):
        from src.pipeline.detect import ComicTextDetector
        self.min_overlap = dcfg.get("min_overlap_px", 64)
        self.max_mask_px = dcfg.get("max_mask_px")
        self.mask_level = dcfg.get("mask_level", 127)
        self.model = ComicTextDetector(dcfg["weights"], repo_dir=dcfg.get("repo_dir", "third_party/comic-text-detector"),
                                       device=dcfg.get("device", "cpu"))
        self.cache: dict[tuple[str, int], tuple[list, np.ndarray, tuple[int, int]]] = {}

    def _page(self, book: str, page_index: int, img: np.ndarray):
        key = (book, page_index)
        if key not in self.cache:
            regions, _, raw = self.model.detect_with_raw(img)
            text = raw > self.mask_level
            self.cache[key] = ([tuple(r.bbox) for r in regions], np.packbits(text, axis=1), text.shape)
        return self.cache[key]

    def boxes(self, book: str, page_index: int, img: np.ndarray) -> list[tuple[int, int, int, int]]:
        return self._page(book, page_index, img)[0]

    def mask_px(self, book: str, page_index: int, img: np.ndarray, win: tuple[int, int, int, int]) -> int:
        _, packed, (h, w) = self._page(book, page_index, img)
        text = np.unpackbits(packed, axis=1, count=w)
        return int(text[win[1]:win[3], win[0]:win[2]].sum())

    def clear(self, book: str, page_index: int, img: np.ndarray, win: tuple[int, int, int, int]) -> bool:
        if any(_overlap(b, win) >= self.min_overlap for b in self.boxes(book, page_index, img)):
            return False
        return self.max_mask_px is None or self.mask_px(book, page_index, img, win) < self.max_mask_px

    def reset(self) -> None:
        self.cache.clear()


def variants_per_window(cfg: dict) -> int:
    """Text renderings per accepted window (train split: 3; test/val: 1). Quotas count windows."""
    k = int(cfg.get("variants_per_window", 1))
    if k < 1:
        raise ValueError(f"variants_per_window must be >= 1, got {k}")
    return k


def window_key(row: dict) -> tuple:
    return (row["book"], row["page"], row["x"], row["y"])


def generate_title(ds: Manga109, book: str, cands: list[dict], need: dict[str, int], pool: list[str],
                   cfg: dict, out_root: Path, rng: np.random.Generator, detector: PageDetector | None,
                   stats: Counter) -> list[dict]:
    size = cfg["crop_px"]
    n_var = variants_per_window(cfg)
    pages = {p.index: p for p in ds.pages(book)}
    need = dict(need)
    used: dict[int, list[tuple[int, int, int, int]]] = {}
    rows = []
    if detector is not None:
        detector.reset()  # the cache holds one title's pages
    order = rng.permutation(len(cands))
    # windows still ahead that could host each type: a window goes to its scarcest wanted type
    left = Counter(bg for c in cands for bg in c["types"])
    img_cache: dict[int, np.ndarray] = {}
    for ci in order:
        if not any(need.values()):
            break
        c = cands[ci]
        left.subtract(c["types"])
        win = (c["x"], c["y"], c["x"] + size, c["y"] + size)
        wins = used.get(c["page"], [])
        if len(wins) >= cfg["max_crops_per_page"] or any(_overlap(win, u) for u in wins):
            continue
        wanted = [bg for bg in BACKGROUNDS if need.get(bg, 0) > 0 and bg in c["types"]]
        if not wanted:
            continue
        page = pages[c["page"]]
        if c["page"] not in img_cache:
            img_cache = {c["page"]: ds.load_image(page)}  # keep one page in memory
        img = img_cache[c["page"]]
        if detector is not None and not detector.clear(book, page.index, img, win):
            stats["rejected_detector"] += 1
            continue
        crop = img[win[1]:win[3], win[0]:win[2]].copy()
        frames = [(f.xmin - win[0], f.ymin - win[1], f.xmax - win[0], f.ymax - win[1]) for f in page.frames]
        made = None
        # scarcest wanted type first; if the window can't host it, try the others
        for bg in sorted(wanted, key=lambda b: ((left[b] + 1) / need[b], BACKGROUNDS.index(b))):
            made = make_sample(crop, bg, rng, pool, cfg, frames)
            if made is not None:
                break
            stats[f"failed_{bg}"] += 1
        if made is None:
            continue
        # the sample found above is variant 0; extra variants re-render text on the same crop and
        # type. With K=1 no extra RNG draws happen, so earlier splits regenerate byte for byte.
        win_idx = len(wins)
        variants = [made]
        for _ in range(1, n_var):
            extra = make_sample(crop, bg, rng, pool, cfg, frames)
            if extra is None:
                stats[f"failed_variant_{bg}"] += 1
            variants.append(extra)
        for k, v in enumerate(variants):
            if v is None:
                continue
            inp, target, mask_pixel, mask_box, meta = v
            sid = f"{safe_name(book)}_{page.index:03d}_{win_idx:02d}" + (f"v{k}" if n_var > 1 else "")
            meta = {**meta, "split": cfg["split"], "book": book, "page": page.index,
                    "crop_xywh": [c["x"], c["y"], size, size], "seed": cfg["seed"]}
            if n_var > 1:
                meta["variant"] = k
            write_atomic(out_root, Sample(sid, inp, target, mask_pixel, mask_box, meta))
            stats[f"made_{bg}"] += 1
            row = {"sample_id": sid, "background": bg, "book": book, "page": page.index, "x": c["x"],
                   "y": c["y"], "font": meta["font"]["file"], "font_px": meta["font_px"],
                   "vertical": meta["layout"]["vertical"], "style": meta["style"]["name"],
                   "bubble": meta["bubble"]["shape"] if meta["bubble"] else "",
                   "text_px": int(mask_pixel.sum()), "box_px": int(mask_box.sum()),
                   "blur_sigma": meta["degradation"]["blur_sigma"],
                   "jpeg_quality": meta["degradation"]["jpeg_quality"] or "", "text": meta["text"]}
            if n_var > 1:
                row["variant"] = k
            rows.append(row)
        used.setdefault(c["page"], []).append(win)
        need[bg] -= 1  # quotas count windows, not samples
    return rows


def write_atomic(root: Path, s: Sample) -> Path:
    """save_sample into a hidden temp folder, then rename it into place (io.sample_dirs treats
    every visible folder as a complete sample)."""
    tmp = root / f".tmp-{s.sample_id}"
    if tmp.exists():
        shutil.rmtree(tmp)
    save_sample(root, replace(s, sample_id=tmp.name))
    final = root / s.sample_id
    if final.exists():
        raise FileExistsError(f"{final} already exists")
    os.rename(tmp, final)
    return final


# ---------------------------------------------------------------- run

def _prepare_root(out_root: Path, overwrite: bool) -> None:
    if out_root.exists() and any(out_root.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{out_root} is not empty; pass --overwrite to replace it")
        if not (out_root / "config.yaml").is_file():
            raise FileExistsError(f"{out_root} is not empty and has no config.yaml; refusing to clear it")
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    m = yaml.safe_load(Path(cfg["manga109_config"]).read_text())
    cfg.setdefault("manga109_root", m["root"])
    cfg.setdefault("split_ratios", m["split_ratios"])
    cfg.setdefault("split_seed", m["split_seed"])
    cfg.setdefault("keepout_margin", m["keepout_margin"])
    return cfg


def run(cfg: dict, overwrite: bool = False, books: list[str] | None = None, log=print) -> dict:
    t0 = time.time()
    root = Path(cfg["manga109_root"])
    ds = Manga109(root)
    split_titles = split_books(ds.books(), cfg["split_ratios"], cfg["split_seed"])[cfg["split"]]
    titles = sorted(books) if books else split_titles
    stray = sorted(set(titles) - set(split_titles))
    if stray:
        raise ValueError(f"not in the {cfg['split']} split: {stray}")
    for f in cfg["fonts"]:
        if not Path(f["path"]).is_file():
            raise FileNotFoundError(f"{f['path']} missing; run python scripts/download_models.py")
        f["sha256"] = sha256(f["path"])
    totals = {bg: int(n) for bg, n in cfg["types"].items()}
    unknown = set(totals) - set(BACKGROUNDS)
    if unknown:
        raise ValueError(f"unknown background types {unknown}")
    if len({safe_name(t) for t in split_titles}) != len(split_titles):
        raise ValueError("two titles map to the same sample-id prefix")
    check_params(cfg.get("classifier"))
    n_var = variants_per_window(cfg)
    # everything that can fail fast does so before out_root is touched
    pool = text_pool(ds, split_titles, [font_cmap(f["path"]) for f in cfg["fonts"]], cfg["text"])
    if not pool:
        raise ValueError("empty text pool: no transcription passes the text filters")
    dcfg = cfg["filters"]["detector"]
    detector = PageDetector(dcfg) if dcfg.get("enabled") else None
    out_root = Path(cfg["out_root"])
    _prepare_root(out_root, overwrite)
    # written now so an interrupted run's folder can still be cleared with --overwrite;
    # complete: true only once every sample and the manifest are written
    base = {**cfg, "titles": titles, "git_commit": _git_commit(), "python": sys.version.split()[0]}
    (out_root / "config.yaml").write_text(yaml.safe_dump({**base, "complete": False}, sort_keys=False,
                                                         allow_unicode=True))
    log(f"{len(titles)} {cfg['split']} titles, text pool {len(pool)} strings")
    census, rngs = {}, {}
    for b in titles:
        rngs[b] = title_rng(cfg["seed"], cfg["split"], b)
        census[b] = census_title(ds, root, b, cfg, rngs[b])
        log(f"  census {b}: {len(census[b])} windows, "
            + ", ".join(f"{bg} {sum(bg in c['types'] for c in census[b])}" for bg in BACKGROUNDS))
    quotas = compute_quotas(census, totals, cfg)
    (out_root / "census.json").write_text(json.dumps(census, ensure_ascii=False) + "\n", encoding="utf-8")

    stats: Counter = Counter()
    rows = []
    for b in titles:
        need = quotas[b]
        if not any(need.values()):
            continue
        made = generate_title(ds, b, census[b], need, pool, cfg, out_root, rngs[b], detector, stats)
        rows += made
        log(f"  {b}: {len({window_key(r) for r in made})} windows, {len(made)} samples "
            f"(quota {sum(need.values())} windows)")
    rows.sort(key=lambda r: r["sample_id"])
    fields = MANIFEST_FIELDS + (("variant",) if n_var > 1 else ())
    with open(out_root / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    # quotas, totals and shortfall count windows (crops); "made" counts samples (= windows x variants)
    made_by = Counter(r["background"] for r in rows)
    windows_by = Counter(bg for (bg, _) in {(r["background"], window_key(r)) for r in rows})
    shortfall = {bg: totals[bg] - windows_by.get(bg, 0) for bg in totals if windows_by.get(bg, 0) < totals[bg]}
    record = {**base, "complete": True, "quotas": quotas, "made": dict(made_by),
              "made_windows": dict(windows_by), "shortfall": shortfall,
              "stats": dict(stats), "seconds": round(time.time() - t0, 1)}
    (out_root / "config.yaml").write_text(yaml.safe_dump(record, sort_keys=False, allow_unicode=True))
    return record


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data/synth_test.yaml")
    ap.add_argument("--out-root", default=None, help="override out_root")
    ap.add_argument("--manga109-root", default=None, help="override the Manga109 root (e.g. data/manga109_mock)")
    ap.add_argument("--books", nargs="+", default=None,
                    help="only these titles (must be in the split). Census and quotas then cover only these "
                         "titles, so they get the whole split's totals: for debugging, not for sharding")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-detector", action="store_true", help="skip the comic-text-detector filter")
    ap.add_argument("--overwrite", action="store_true", help="replace an earlier run in out_root")
    ap.add_argument("--debug", action="store_true",
                    help="5 windows per type (x variants_per_window samples), 15 census pages per title, CPU, into '<out_root>_debug' "
                         "(overwrites only a folder whose name ends in _debug), plus a contact sheet")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.manga109_root:
        cfg["manga109_root"] = args.manga109_root
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.out_root:
        cfg["out_root"] = args.out_root
    if args.no_detector:
        cfg["filters"]["detector"]["enabled"] = False
    if args.debug:
        cfg["types"] = {bg: min(int(n), 5) for bg, n in cfg["types"].items()}
        cfg["census"]["max_pages_per_title"] = 15
        cfg["filters"]["detector"]["device"] = "cpu"
        if not args.out_root:
            cfg["out_root"] = cfg["out_root"].rstrip("/") + "_debug"
    out_root = Path(cfg["out_root"])
    overwrite = args.overwrite or (args.debug and out_root.name.endswith("_debug"))
    rec = run(cfg, overwrite=overwrite, books=args.books)
    print(f"made {rec['made']} samples, {rec['made_windows']} windows -> {out_root}  shortfall {rec['shortfall'] or 'none'}  "
          f"stats {rec['stats']}  {rec['seconds']} s")
    if args.debug:
        from src.data.synth.sheet import contact_sheet
        sheet = Path("results/debug/synth") / f"{out_root.name}.jpg"
        contact_sheet(out_root, sheet)
        print(f"contact sheet -> {sheet}")


if __name__ == "__main__":
    main()
