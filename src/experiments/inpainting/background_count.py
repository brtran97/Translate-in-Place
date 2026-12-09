"""Background count of real text regions (Exp. 1 stage 1, step 3).

Labels the background behind every real text region with the rule-based classifier
(src/data/background.py), text pixels left out, on the Manga109 test split and OpenMantra.
Plan: plans/2026-12-08-background-count.md (local); decisions in docs/decision_log.md.

Regions:
  manga109    one per annotated text box (sound effects are not annotated as text), grown by
              region.margin_px.
  openmantra  its boxes cover the whole bubble, so a bubble's region is the union of the
              comic-text-detector blocks whose centre lies inside the bubble box, clipped to it.
              A bubble with no such block is `undetected`.
Pixels used (`valid`): the region minus the detector's refined text mask dilated
region.text_dilate_px, minus the other regions' boxes on the page, minus the COO sound-effect
polygons (Manga109). Fewer than the classifier's min_valid_px left -> `too_small`.

Outputs in <out_root>/: config.yaml (complete: false until the end), per_region.csv (ids,
labels and features, no coordinates: Manga109 box coordinates would reproduce the annotations),
summary.json. Detector output is cached per page under cache_dir (gitignored, derived from
licensed pages), so reruns with another margin or dilation skip detection.

Usage:
    python -m src.experiments.inpainting.background_count run
    python -m src.experiments.inpainting.background_count run --debug     # 5 pages per dataset + overlays
    python -m src.experiments.inpainting.background_count run --dilate 3 --suffix _d3
    python -m src.experiments.inpainting.background_count correct --run results/inpainting/background_count \\
        --labels results/debug/background_count_check/labels.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.data.background import LABELS, check_params, classify
from src.data.manga109 import Manga109, load_coo_polygons, split_books
from src.data.openmantra import load_openmantra
from src.data.synth.generate import _git_commit, colour_frac, sha256
from src.pipeline.masks import dilate

DATASETS = ("manga109", "openmantra")
OUT_LABELS = LABELS + ("too_small", "undetected")
FEATURES = ("mean", "dark_frac", "white_frac", "edge_frac", "tone_frac", "tone_rough", "periodic_peak")
CSV_FIELDS = ("dataset", "book", "page", "region_id", "label", "box_area", "n_valid", "colour", "n_blocks") + FEATURES


# ---------------------------------------------------------------- pages and regions

@dataclass(frozen=True)
class PageRef:
    dataset: str
    book: str
    index: int
    image_path: str
    boxes: tuple  # ((region_id, (x0, y0, x1, y1)), ...): Manga109 text boxes / OpenMantra bubble boxes


@dataclass
class Region:
    dataset: str
    book: str
    page: int
    region_id: str
    box: tuple[int, int, int, int] | None  # None: no detected block (OpenMantra)
    rect: tuple[int, int, int, int] | None = None  # box grown by the margin, clipped
    n_blocks: int = 0


def list_pages(cfg: dict, dataset: str) -> list[PageRef]:
    if dataset == "manga109":
        m = yaml.safe_load(Path(cfg["manga109_config"]).read_text())
        root = cfg.get("manga109_root") or m["root"]
        ds = Manga109(root)
        books = split_books(ds.books(), m["split_ratios"], m["split_seed"])[cfg["split"]]
        return [PageRef("manga109", p.book, p.index, p.image_path,
                        tuple((t.id, (t.xmin, t.ymin, t.xmax, t.ymax)) for t in p.text_boxes))
                for b in books for p in ds.pages(b)]
    if dataset == "openmantra":
        return [PageRef("openmantra", p.book, p.index, p.image_path,
                        tuple((str(i), (b.xmin, b.ymin, b.xmax, b.ymax)) for i, b in enumerate(p.bubbles)))
                for p in load_openmantra(cfg["openmantra_root"])]
    raise ValueError(f"unknown dataset {dataset!r}")


def load_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _clip(b, w: int, h: int) -> tuple[int, int, int, int]:
    return (min(max(int(b[0]), 0), w), min(max(int(b[1]), 0), h),
            min(max(int(b[2]), 0), w), min(max(int(b[3]), 0), h))


def match_blocks(bubbles, blocks) -> dict[str, list]:
    """Assign each detector block to the smallest bubble box that contains its centre."""
    out: dict[str, list] = {rid: [] for rid, _ in bubbles}
    for blk in blocks:
        cx, cy = (blk[0] + blk[2]) / 2, (blk[1] + blk[3]) / 2
        inside = [(rid, b) for rid, b in bubbles if b[0] <= cx < b[2] and b[1] <= cy < b[3]]
        if inside:
            rid, _ = min(inside, key=lambda rb: (rb[1][2] - rb[1][0]) * (rb[1][3] - rb[1][1]))
            out[rid].append(blk)
    return out


def page_regions(page: PageRef, blocks, shape: tuple[int, int], margin: int) -> list[Region]:
    h, w = shape
    regions = []
    if page.dataset == "manga109":
        for rid, b in page.boxes:
            regions.append(Region(page.dataset, page.book, page.index, rid, _clip(b, w, h)))
    else:
        assigned = match_blocks(page.boxes, blocks)
        for rid, b in page.boxes:
            blk = assigned[rid]
            if not blk:
                regions.append(Region(page.dataset, page.book, page.index, rid, None))
                continue
            u = (min(x[0] for x in blk), min(x[1] for x in blk), max(x[2] for x in blk), max(x[3] for x in blk))
            u = (max(u[0], b[0]), max(u[1], b[1]), min(u[2], b[2]), min(u[3], b[3]))  # clip to the bubble
            regions.append(Region(page.dataset, page.book, page.index, rid, _clip(u, w, h), n_blocks=len(blk)))
    for r in regions:
        if r.box is not None:
            x0, y0, x1, y1 = r.box
            r.rect = _clip((x0 - margin, y0 - margin, x1 + margin, y1 + margin), w, h)
    return regions


def valid_masks(regions: list[Region], text_mask: np.ndarray, coo: list[np.ndarray], dilate_px: int,
                interior: bool = True) -> list:
    """Per region, the bool mask (over its rect) of pixels the classifier may use, or None.
    interior=False keeps only the ring between the box and its margin-grown rect."""
    h, w = text_mask.shape
    blocked = dilate(text_mask.astype(np.uint8) * 255, dilate_px) > 0 if dilate_px > 0 else text_mask.astype(bool)
    if coo:
        sfx = np.zeros((h, w), np.uint8)
        cv2.fillPoly(sfx, coo, 255)
        blocked |= sfx > 0
    cover = np.zeros((h, w), np.int16)  # how many region boxes cover each pixel
    for r in regions:
        if r.box is not None:
            cover[r.box[1]:r.box[3], r.box[0]:r.box[2]] += 1
    out = []
    for r in regions:
        if r.box is None:
            out.append(None)
            continue
        x0, y0, x1, y1 = r.rect
        own = np.zeros((y1 - y0, x1 - x0), np.int16)
        own[r.box[1] - y0:r.box[3] - y0, r.box[0] - x0:r.box[2] - x0] = 1
        others = (cover[y0:y1, x0:x1] - own) > 0
        v = ~blocked[y0:y1, x0:x1] & ~others
        out.append(v if interior else v & (own == 0))
    return out


def classify_regions(img: np.ndarray, regions: list[Region], valids: list, params: dict, colour_max: float) -> list[dict]:
    p = check_params(params)
    rows = []
    for r, v in zip(regions, valids):
        row = {"dataset": r.dataset, "book": r.book, "page": r.page, "region_id": r.region_id,
               "n_blocks": r.n_blocks if r.dataset == "openmantra" else "", **{f: "" for f in FEATURES}}
        if r.box is None:
            rows.append({**row, "label": "undetected", "box_area": 0, "n_valid": 0, "colour": ""})
            continue
        x0, y0, x1, y1 = r.rect
        crop = img[y0:y1, x0:x1]
        n_valid = int(v.sum())
        row.update(box_area=(r.box[2] - r.box[0]) * (r.box[3] - r.box[1]), n_valid=n_valid,
                   colour=int(crop.size > 0 and colour_frac(crop) > colour_max))
        if n_valid < p["min_valid_px"]:
            rows.append({**row, "label": "too_small"})
            continue
        res = classify(crop, v, p)
        rows.append({**row, "label": res.label, **{f: res.features[f] for f in FEATURES}})
    return rows


# ---------------------------------------------------------------- detector with a disk cache

class CachedDetector:
    """comic-text-detector on whole pages; blocks and the refined mask are cached per page."""

    def __init__(self, dcfg: dict, cache_dir: str | Path, keep_raw: bool = False):
        self.dcfg = dcfg
        self.keep_raw = keep_raw  # also cache the raw segmentation mask (residual-text runner); see full()
        self.sha = sha256(dcfg["weights"]) if Path(dcfg["weights"]).is_file() else None
        self.req_device = dcfg.get("device", "cpu")
        # everything that changes the cached (thresholded) mask is in the key; CPU and CUDA boxes differ by 1-3 px
        tag = (f"ctd_{self.sha[:12]}_{dcfg.get('input_size', 1024)}_{dcfg.get('conf_thresh', 0.4)}"
               f"_m{dcfg.get('mask_level', 127)}_{self.req_device}") if self.sha else "ctd"
        self.dir = Path(cache_dir) / tag
        self.model = None
        self.devices: Counter = Counter()  # device that produced each page's detection, cached or not
        self.hits = self.misses = 0

    @property
    def device(self) -> str | None:
        return ",".join(sorted(self.devices)) or None

    def _path(self, page: PageRef) -> Path:
        return self.dir / page.dataset / page.book / f"{page.index:04d}.npz"

    def _load_model(self):
        from src.pipeline.detect import ComicTextDetector
        if self.sha is None:
            raise FileNotFoundError(f"{self.dcfg['weights']} missing; run python scripts/download_models.py")
        self.model = ComicTextDetector(self.dcfg["weights"], repo_dir=self.dcfg.get("repo_dir", "third_party/comic-text-detector"),
                                       device=self.dcfg.get("device", "cpu"), input_size=self.dcfg.get("input_size", 1024),
                                       conf_thresh=self.dcfg.get("conf_thresh", 0.4))

    def __call__(self, page: PageRef, img: np.ndarray) -> tuple[list, np.ndarray]:
        blocks, text, _ = self._get(page, img)
        return blocks, text

    def full(self, page: PageRef, img: np.ndarray) -> tuple[list, np.ndarray, np.ndarray]:
        """(blocks, refined text mask as bool, raw mask as uint8 0-255). Needs keep_raw."""
        if not self.keep_raw:
            raise ValueError("CachedDetector.full() needs keep_raw=True")
        return self._get(page, img)

    def _get(self, page: PageRef, img: np.ndarray):
        path = self._path(page)
        if path.is_file():
            with np.load(path) as z:
                if not self.keep_raw or "raw" in z.files:  # a file without the raw mask is a miss for keep_raw
                    h, w = (int(v) for v in z["shape"])
                    blocks = [tuple(int(v) for v in b) for b in z["blocks"]]
                    text = np.unpackbits(z["mask"], axis=1, count=w)[:h].astype(bool)
                    raw = z["raw"] if self.keep_raw else None
                    self.devices[str(z["device"]) if "device" in z.files else self.req_device] += 1
                    self.hits += 1
                    return blocks, text, raw
        if self.model is None:
            self._load_model()
        regions, mask, raw = self.model.detect_with_raw(img)
        blocks = [tuple(int(v) for v in r.bbox) for r in regions]
        text = mask > self.dcfg.get("mask_level", 127)
        raw = np.asarray(raw, np.uint8)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name("." + path.name)
        extra = {"raw": raw} if self.keep_raw else {}
        with open(tmp, "wb") as f:
            np.savez_compressed(f, blocks=np.array(blocks, np.int32).reshape(-1, 4), mask=np.packbits(text, axis=1),
                                shape=np.array(text.shape), device=np.array(self.model.device), **extra)
        tmp.replace(path)
        self.devices[self.model.device] += 1
        self.misses += 1
        return blocks, text, raw if self.keep_raw else None


# ---------------------------------------------------------------- run

def process_page(page: PageRef, det, cfg: dict, coo: list | None = None, img: np.ndarray | None = None):
    """(regions, valid masks, rows, image) for one page."""
    rc = cfg["region"]
    img = load_image(page.image_path) if img is None else img
    blocks, text = det(page, img)
    if text.shape != img.shape[:2]:
        raise ValueError(f"{page.book} p{page.index}: detector mask {text.shape} vs image {img.shape[:2]}")
    regions = page_regions(page, blocks, img.shape[:2], rc["margin_px"])
    valids = valid_masks(regions, text, coo or [], rc["text_dilate_px"], rc.get("interior", True))
    rows = classify_regions(img, regions, valids, cfg.get("classifier") or {}, rc["colour_frac_max"])
    return regions, valids, rows, img


def summarize(rows: list[dict], n_pages: dict[str, int] | None = None) -> dict:
    """Counts and shares per dataset. n_pages: pages processed per dataset (some have no text)."""
    out = {}
    for dsn in sorted({r["dataset"] for r in rows}):
        rs = [r for r in rows if r["dataset"] == dsn]
        counts = Counter(r["label"] for r in rs)
        lab = [r for r in rs if r["label"] in LABELS]
        n_lab = len(lab)
        area = Counter()
        for r in lab:
            area[r["label"]] += int(r["box_area"])
        tot_area = sum(area.values())
        titles = defaultdict(Counter)
        for r in rs:
            titles[r["book"]][r["label"]] += 1
        out[dsn] = {
            "n_regions": len(rs),
            "n_pages": (n_pages or {}).get(dsn),
            "n_pages_with_regions": len({(r["book"], r["page"]) for r in rs}),
            "counts": {k: counts.get(k, 0) for k in OUT_LABELS},
            # 6 decimals so documents round once (e.g. 2 / 1,346 = 0.149% is 0.1%, not 0.0015 -> 0.2%)
            "share": {k: round(counts.get(k, 0) / n_lab, 6) if n_lab else None for k in LABELS},
            "area_share": {k: round(area[k] / tot_area, 6) if tot_area else None for k in LABELS},
            "n_colour": sum(1 for r in lab if r["colour"] == 1),
            "per_title": {t: {k: c.get(k, 0) for k in OUT_LABELS} for t, c in sorted(titles.items())},
        }
    return out


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    check_params(cfg.get("classifier"))
    return cfg


def select_pages(pages: list[PageRef], n: int, seed: int) -> list[PageRef]:
    """n pages drawn with a fixed seed, in dataset order (for --debug)."""
    rng = np.random.default_rng(seed)
    idx = sorted(rng.choice(len(pages), size=min(n, len(pages)), replace=False))
    return [pages[i] for i in idx]


def _prepare(out_root: Path, overwrite: bool) -> None:
    if out_root.exists() and any(out_root.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{out_root} is not empty; pass --overwrite to replace it")
        if not (out_root / "config.yaml").is_file():
            raise FileExistsError(f"{out_root} has no config.yaml; refusing to clear it")
        for f in out_root.iterdir():
            if f.is_file():
                f.unlink()
    out_root.mkdir(parents=True, exist_ok=True)


def run(cfg: dict, overwrite: bool = False, pages_per_dataset: int | None = None, det=None,
        overlay_dir: Path | None = None, log=print) -> dict:
    t0 = time.time()
    out_root = Path(cfg["out_root"])
    pages = {d: list_pages(cfg, d) for d in cfg["datasets"]}
    if pages_per_dataset:
        pages = {d: select_pages(p, pages_per_dataset, cfg["seed"]) for d, p in pages.items()}
    check_params(cfg.get("classifier"))
    rc = cfg["region"]
    if rc["margin_px"] < 0 or rc["text_dilate_px"] < 0:
        raise ValueError("region.margin_px and region.text_dilate_px must be >= 0")
    if not rc.get("interior", True) and rc["margin_px"] <= 0:
        raise ValueError("region.interior false (ring only) needs margin_px > 0")
    det = det or CachedDetector(cfg["detector"], cfg["cache_dir"])
    _prepare(out_root, overwrite)
    base = {**cfg, "git_commit": _git_commit(), "python": sys.version.split()[0],
            "detector_sha256": getattr(det, "sha", None),
            "pages": {d: len(p) for d, p in pages.items()}}
    (out_root / "config.yaml").write_text(yaml.safe_dump({**base, "complete": False}, sort_keys=False, allow_unicode=True))
    rows: list[dict] = []
    m109_root = None
    if "manga109" in pages:
        m = yaml.safe_load(Path(cfg["manga109_config"]).read_text())
        m109_root = cfg.get("manga109_root") or m["root"]
    coo_cache: dict[str, dict] = {}
    for dsn, plist in pages.items():
        for i, page in enumerate(plist):
            coo = None
            if dsn == "manga109":
                if page.book not in coo_cache:
                    coo_cache = {page.book: load_coo_polygons(m109_root, page.book)}  # one title at a time
                coo = coo_cache[page.book].get(page.index, [])
            regions, valids, prow, img = process_page(page, det, cfg, coo)
            rows += prow
            if overlay_dir is not None:
                overlay_dir.mkdir(parents=True, exist_ok=True)
                vis = draw_overlay(img, regions, valids, prow)
                cv2.imwrite(str(overlay_dir / f"{dsn}_{page.book}_{page.index:03d}.jpg"),
                            cv2.cvtColor(vis, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
            if (i + 1) % 100 == 0:
                log(f"  {dsn}: {i + 1}/{len(plist)} pages, {time.time() - t0:.0f} s")
        log(f"{dsn}: {len(plist)} pages, {sum(r['dataset'] == dsn for r in rows)} regions")
    with open(out_root / "per_region.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows, {d: len(p) for d, p in pages.items()})
    (out_root / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    record = {**base, "complete": True, "device": getattr(det, "device", None),
              "detector_cache": {"hits": getattr(det, "hits", None), "misses": getattr(det, "misses", None)},
              "seconds": round(time.time() - t0, 1)}
    (out_root / "config.yaml").write_text(yaml.safe_dump(record, sort_keys=False, allow_unicode=True))
    return {"record": record, "summary": summary}


# ---------------------------------------------------------------- overlays (licensed pixels: results/debug only)

COLOURS = {"white": (0, 160, 255), "screentone": (0, 190, 0), "line_art": (230, 120, 0),
           "dark_fill": (200, 0, 200), "too_small": (255, 0, 0)}


def draw_overlay(img: np.ndarray, regions: list[Region], valids: list, rows: list[dict]) -> np.ndarray:
    """Region outlines coloured by label, the pixels the classifier used tinted, label names."""
    vis = img.copy()
    for r, v, row in zip(regions, valids, rows):
        if r.box is None:
            continue
        col = np.array(COLOURS.get(row["label"], (128, 128, 128)), np.float32)
        x0, y0, x1, y1 = r.rect
        sub = vis[y0:y1, x0:x1].astype(np.float32)
        sub[v] = 0.65 * sub[v] + 0.35 * col
        vis[y0:y1, x0:x1] = sub.astype(np.uint8)
        cv2.rectangle(vis, (x0, y0), (x1 - 1, y1 - 1), tuple(int(c) for c in col), 2)
        cv2.putText(vis, row["label"][:5], (x0, max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    tuple(int(c) for c in col), 1, cv2.LINE_AA)
    return vis


# ---------------------------------------------------------------- corrected shares

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    hw = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - hw), min(1.0, c + hw))


def correct_shares(pred_totals: dict[str, float], hand: list[tuple]) -> dict[str, float]:
    """Re-split each predicted bucket by the hand labels' P(true | pred) and sum by true label.
    pred_totals: {pred label: count or area}; hand: [(pred, true), ...] or [(pred, true, weight), ...]
    with true in LABELS (a weight makes P(true | pred) a weighted fraction, e.g. by box area)."""
    by_pred: dict[str, Counter] = defaultdict(Counter)
    for h in hand:
        by_pred[h[0]][h[1]] += h[2] if len(h) > 2 else 1
    est = Counter()
    for p, n in pred_totals.items():
        if n == 0:
            continue
        c = by_pred.get(p)
        if not c:
            raise ValueError(f"no usable hand labels for predicted {p!r}, which has {n} regions")
        tot = sum(c.values())
        for t, k in c.items():
            est[t] += n * k / tot
    s = sum(est.values())
    if s == 0:
        raise ValueError("nothing to correct: no labeled regions")
    return {t: est[t] / s for t in LABELS}


def precision_floor(pred_totals: dict[str, float], hand: list[tuple], label: str, lo: float) -> float:
    """Corrected share of `label` with its own bucket's precision P(label | pred=label) at `lo`
    (e.g. its Wilson lower bound) and every other fraction at its estimate. The bootstrap can't
    show this uncertainty when the bucket's hand labels all agree."""
    by_pred: dict[str, Counter] = defaultdict(Counter)
    for h in hand:
        by_pred[h[0]][h[1]] += h[2] if len(h) > 2 else 1
    N = sum(pred_totals.values())
    got = 0.0
    for p, n in pred_totals.items():
        c = by_pred.get(p)
        if not n or not c:
            continue
        frac = c[label] / sum(c.values())
        got += n * (min(frac, lo) if p == label else frac)
    return got / N if N else float("nan")


def _hand_value(raw: str) -> str:
    """A filled-in `true` cell: a label (w/s/l/d or the full name), 'x' (unclear) or blank."""
    from src.data.background_check import SHORT
    t = raw.strip().lower()
    t = SHORT.get(t, t)
    if t in LABELS or t in ("x", ""):
        return t
    raise ValueError(f"unknown hand label {raw!r}: use w / s / l / d (or the full label), x, or leave it blank")


def correct(run_dir: Path, labels_csv: Path, n_boot: int = 10000, seed: int = 0,
            per_dataset: tuple[str, ...] = ("line_art",)) -> dict:
    """Corrected shares from hand labels. Labels in `per_dataset` use each dataset's own hand
    labels (their confusion differs by dataset); the others pool both datasets."""
    rec = yaml.safe_load((run_dir / "config.yaml").read_text())
    if not rec.get("complete"):
        raise ValueError(f"{run_dir} is not a complete run")
    with open(run_dir / "per_region.csv", newline="", encoding="utf-8") as f:
        regions = list(csv.DictReader(f))
    index = {(r["dataset"], r["book"], r["page"], r["region_id"]): r for r in regions}
    with open(labels_csv, newline="", encoding="utf-8") as f:
        lab = list(csv.DictReader(f))
    hand_rows, bad = [], []
    for r in lab:
        key = (r["dataset"], r["book"], r["page"], r["region_id"])
        reg = index.get(key)
        if reg is None or reg["label"] != r["pred"]:
            bad.append(key)
            continue
        hand_rows.append({"dataset": r["dataset"], "book": r["book"], "page": r["page"], "region_id": r["region_id"],
                          "pred": r["pred"], "true": _hand_value(r["true"]), "area": int(reg["box_area"])})
    if bad:
        raise ValueError(f"{len(bad)} hand-labeled regions are missing from {run_dir} or have another label there "
                         f"(labels made on a different run?), e.g. {bad[0]}")
    used = [h for h in hand_rows if h["true"] in LABELS]
    rng = np.random.default_rng(seed)
    out: dict = {"n_hand": len(hand_rows), "n_used": len(used),
                 "n_unclear": sum(h["true"] == "x" for h in hand_rows),
                 "n_blank": sum(h["true"] == "" for h in hand_rows),
                 "per_dataset_labels": list(per_dataset), "agreement": {}, "agreement_by_dataset": {}, "datasets": {}}

    def agree(hs):
        res = {}
        for p in LABELS:
            ts = [h["true"] for h in hs if h["pred"] == p]
            k = sum(t == p for t in ts)
            lo, hi = wilson(k, len(ts))
            res[p] = {"k": k, "n": len(ts), "rate": round(k / len(ts), 4) if ts else None,
                      "wilson95": [round(lo, 4), round(hi, 4)], "all_agree": bool(ts) and k == len(ts)}
        return res

    out["agreement"] = agree(used)
    for dsn in DATASETS:
        out["agreement_by_dataset"][dsn] = agree([h for h in used if h["dataset"] == dsn])

    def shares(dsn: str, weight: str, per: tuple[str, ...], boot: bool) -> dict:
        rs = [r for r in regions if r["dataset"] == dsn and r["label"] in LABELS]
        tot = Counter()
        for r in rs:
            tot[r["label"]] += 1 if weight == "count" else int(r["box_area"])
        tiles = [h for h in used if h["pred"] not in per or h["dataset"] == dsn]
        hand = [(h["pred"], h["true"], 1 if weight == "count" else h["area"]) for h in tiles]
        point = correct_shares(dict(tot), hand)
        ag = agree(tiles)
        raw = sum(tot.values())
        res = {}
        if boot:
            buckets = defaultdict(list)
            for h in hand:
                buckets[h[0]].append(h)
            boots = np.empty((n_boot, len(LABELS)))
            for b in range(n_boot):
                sample = [hs[i] for hs in buckets.values() for i in rng.integers(len(hs), size=len(hs))]
                sb = correct_shares(dict(tot), sample)
                boots[b] = [sb[t] for t in LABELS]
            lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
        for j, t in enumerate(LABELS):
            e = {"raw": round(tot[t] / raw, 6), "corrected": round(point[t], 6)}
            if boot:
                # an interval only where replicates vary (a bucket whose hand labels all agree can't)
                e["ci95"] = [round(float(lo[j]), 6), round(float(hi[j]), 6)] if hi[j] - lo[j] > 1e-9 else None
                e["floor"] = round(float(precision_floor(dict(tot), hand, t, ag[t]["wilson95"][0])), 6) if ag[t]["n"] else None
            res[t] = e
        return res

    for dsn in sorted({r["dataset"] for r in regions}):
        if not any(r["dataset"] == dsn and r["label"] in LABELS for r in regions):
            out["datasets"][dsn] = None
            continue
        out["datasets"][dsn] = {w: shares(dsn, w, tuple(per_dataset), True) for w in ("count", "area")}
        out["datasets"][dsn]["count_pooled"] = shares(dsn, "count", (), False)
    out.update(n_boot=n_boot, seed=seed, labels_csv=str(labels_csv),
               method=("each predicted label's regions re-split by P(true | pred) from the hand labels "
                       f"(labels {list(per_dataset)} per dataset, the others pooled over both datasets), "
                       "summed by true label. area: hand tiles weighted by box area. ci95: 2.5-97.5 percentiles "
                       "of resampling hand labels within each predicted label (null where no replicate varies); "
                       "it can't include the precision of a label whose hand labels all agree. floor: the share "
                       "with that label's own precision at its Wilson 95% lower bound, every other fraction at "
                       "its estimate."))
    (run_dir / "corrected.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    with open(run_dir / "hand_labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "book", "page", "region_id", "pred", "true"])
        w.writeheader()
        w.writerows({k: h[k] for k in w.fieldnames} for h in hand_rows)
    return out


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run", help="count background types of real text regions")
    a.add_argument("--config", default="configs/data/background_count.yaml")
    a.add_argument("--datasets", nargs="+", choices=DATASETS, default=None)
    a.add_argument("--margin", type=int, default=None, help="override region.margin_px")
    a.add_argument("--dilate", type=int, default=None, help="override region.text_dilate_px")
    a.add_argument("--ring-only", action="store_true", help="use only the ring outside the box (region.interior false)")
    a.add_argument("--suffix", default="", help="appended to out_root (e.g. _d3 for a sensitivity run)")
    a.add_argument("--pages", type=int, default=None, help="only this many seeded pages per dataset")
    a.add_argument("--overlays", default=None, help="write per-page overlays here (licensed pixels: results/debug/)")
    a.add_argument("--overwrite", action="store_true")
    a.add_argument("--debug", action="store_true",
                   help="5 seeded pages per dataset into '<out_root>_debug', overlays in results/debug/background_count/")
    b = sub.add_parser("correct", help="corrected shares from scored hand labels")
    b.add_argument("--run", required=True, help="a run folder with per_region.csv")
    b.add_argument("--labels", required=True, help="labels.csv from background_check make --from-count, filled in")
    b.add_argument("--n-boot", type=int, default=10000)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--per-dataset", nargs="*", default=["line_art"], choices=LABELS,
                   help="predicted labels corrected with each dataset's own hand labels (default line_art); "
                        "the others pool both datasets. Pass nothing to pool all")
    args = ap.parse_args(argv)
    logging.disable(logging.INFO)  # comic-text-detector sets INFO logging on import

    if args.cmd == "correct":
        out = correct(Path(args.run), Path(args.labels), args.n_boot, args.seed, tuple(args.per_dataset))
        print(json.dumps({k: out[k] for k in ("n_hand", "n_used", "n_unclear", "n_blank")}))
        for dsn, res in out["datasets"].items():
            if res:
                print(dsn, {t: (v["raw"], v["corrected"], v["ci95"], v["floor"]) for t, v in res["count"].items()})
        return

    cfg = load_config(args.config)
    if args.datasets:
        cfg["datasets"] = args.datasets
    if args.margin is not None:
        cfg["region"]["margin_px"] = args.margin
    if args.dilate is not None:
        cfg["region"]["text_dilate_px"] = args.dilate
    if args.ring_only:
        cfg["region"]["interior"] = False
    cfg["out_root"] = cfg["out_root"].rstrip("/") + args.suffix
    pages, overlays = args.pages, Path(args.overlays) if args.overlays else None
    if args.debug:
        cfg["out_root"] += "_debug"
        pages = pages or 5
        overlays = overlays or Path("results/debug/background_count")
    overwrite = args.overwrite or (args.debug and cfg["out_root"].endswith("_debug"))
    res = run(cfg, overwrite=overwrite, pages_per_dataset=pages, overlay_dir=overlays)
    for dsn, s in res["summary"].items():
        print(f"{dsn}: {s['n_regions']} regions on {s['n_pages']} pages; counts {s['counts']}; share {s['share']}")
    print(f"-> {cfg['out_root']} ({res['record']['seconds']} s)" + (f", overlays in {overlays}" if overlays else ""))


if __name__ == "__main__":
    main()
