"""Real-page evaluation of text removal: residual-text score (Exp. 1 stage 1, step 4).

For each page of the frozen real-page set (all 214 OpenMantra pages + 10 seeded pages per Manga109
test title, configs/data/real_pages.csv) and each inference mask:
  1. comic-text-detector on the input page (cached: blocks, refined mask, raw mask); blocks mostly
     inside a Manga109 COO sound-effect polygon are dropped (neither inpainted nor scored);
  2. the inference mask from those blocks (pixel / pixel_dil<N> / box, as in run_eval);
  3. inpaint with the inpainting config's inpainter, check it left the pixels outside the hole alone,
     put the originals back;
  4. score every kept input region on the output (src/eval/residual_text.py): detector again on the
     output (the gate) + manga-ocr on the region's crop, letters/digits and punctuation counted.
The input crops are read once (cached), giving letters_in, the reference.

Subcommands:
  freeze    draw the page set and write configs/data/real_pages.csv (ids only)
  run       one inpainting condition -> results/inpainting/<config stem>_real/
  compare   paired page bootstrap between runs and between inference masks (per dataset)
  check     hand-check of the score: `make` a blind sheet, `score` the filled-in labels

Outputs of `run` (no coordinates and no OCR text in the tracked files: Manga109 boxes and text are
licensed annotations):
  config.yaml      complete: false until the end; inpainter record, page-list SHA-256, detector
                   SHA-256, OCR, gate, devices, peak GPU memory
  per_region.csv   one row per kept input region x inference mask
  per_page.csv     one row per page x inference mask, every page of the set (also pages without regions)
  summary.json     totals and ratios per dataset x mask (and per background type), written last
  outputs/         gitignored: <mask>/<page>.png (lossless, so pages can be rescored) and regions.jsonl
                   (boxes and OCR strings, for the hand-check)

Usage:
    python -m src.experiments.inpainting.real_pages freeze
    python -m src.experiments.inpainting.real_pages run --config configs/inpainting/big_lama.yaml --debug
    python -m src.experiments.inpainting.real_pages run --config configs/inpainting/big_lama.yaml --tune
    python -m src.experiments.inpainting.real_pages run --config configs/inpainting/big_lama.yaml
    python -m src.experiments.inpainting.real_pages compare \\
        --runs results/inpainting/{telea,big_lama,community_lama}_real --out results/inpainting/stage1_real
Plan: plans/2026-12-09-residual-text-runner.md (local); decisions in docs/decision_log.md.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import random
import shutil
import time
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.data.background import LABELS
from src.data.manga109 import Manga109, load_coo_polygons, split_books
from src.data.openmantra import load_openmantra
from src.eval.bootstrap import cluster_weights, interval
from src.eval.image_metrics import composite
from src.eval.residual_text import Gate, raw_px, read_texts, score_input, score_output
from src.experiments.inpainting import background_count as bc
from src.experiments.inpainting.run_eval import _MODE, _check_out_dir, _environment, _git_commit, _pred_outside_maxdiff
from src.pipeline.masks import build_mask
from src.pipeline.run_pipeline import mark_sfx
from src.pipeline.types import TextRegion

DATASETS = ("openmantra", "manga109")
LIST_FIELDS = ("dataset", "book", "page")
REGION_FIELDS = ("dataset", "book", "page", "region_id", "inference_mask", "background", "box_area", "hole_px",
                 "letters_in", "punct_in", "raw_px_in", "overlap_out", "raw_px_out", "gated_out",
                 "ocr_letters_out", "ocr_punct_out", "letters_out_uncapped", "punct_out_uncapped", "letters_out", "punct_out")
PAGE_SUMS = ("letters_in", "punct_in", "raw_px_in", "letters_out", "punct_out", "raw_px_out", "ocr_letters_out",
             "letters_out_uncapped")
PAGE_FIELDS = ("dataset", "book", "page", "inference_mask", "n_regions", "n_sfx", "hole_px", *PAGE_SUMS,
               "n_gated", "n_letters_in_zero", "pred_outside_maxdiff", "seconds_inpaint")
DEFAULT_CONFIG = "configs/data/real_pages.yaml"


# ---------------------------------------------------------------- page set

def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    rp = yaml.safe_load(Path(path).read_text())
    Gate.from_cfg(rp.get("gate"))  # fail early on a bad gate
    return rp


def _manga109(rp: dict) -> tuple[Manga109, dict]:
    m = yaml.safe_load(Path(rp["manga109_config"]).read_text())
    return Manga109(rp.get("manga109_root") or m["root"]), m


def _split_pages(rp: dict, split: str, min_boxes: int = 1) -> list[tuple[str, int]]:
    ds, m = _manga109(rp)
    books = split_books(ds.books(), m["split_ratios"], m["split_seed"])[split]
    return [(b, p.index) for b in books for p in ds.pages(b) if len(p.text_boxes) >= min_boxes]


def freeze(rp: dict) -> list[dict]:
    """The real-page set: every OpenMantra page + `per_title` seeded pages per Manga109 title of the split
    (pages with at least `min_text_boxes` annotated boxes), sorted."""
    sel = rp["selection"]
    rows: list[dict] = []
    if sel.get("openmantra") == "all":
        rows += [{"dataset": "openmantra", "book": p.book, "page": p.index} for p in load_openmantra(rp["openmantra_root"])]
    ms = sel.get("manga109")
    if ms:
        rng = np.random.default_rng(sel["seed"])
        ds, m = _manga109(rp)
        by_book: dict[str, list[int]] = {b: [] for b in split_books(ds.books(), m["split_ratios"], m["split_seed"])[ms["split"]]}
        for b, i in _split_pages(rp, ms["split"], ms.get("min_text_boxes", 1)):
            by_book[b].append(i)
        for b in sorted(by_book):
            cands = sorted(by_book[b])
            if len(cands) < ms["per_title"]:
                raise ValueError(f"{b}: only {len(cands)} pages with text, need {ms['per_title']}")
            for i in sorted(int(v) for v in rng.choice(cands, size=ms["per_title"], replace=False)):
                rows.append({"dataset": "manga109", "book": b, "page": i})
    return sorted(rows, key=lambda r: (DATASETS.index(r["dataset"]), r["book"], r["page"]))


def list_text(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=LIST_FIELDS, lineterminator="\n")
    w.writeheader()
    w.writerows({k: r[k] for k in LIST_FIELDS} for r in rows)
    return buf.getvalue()


def text_sha(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_list(path: str | Path) -> tuple[list[dict], str]:
    text = Path(path).read_text(encoding="utf-8")
    rows = [{"dataset": r["dataset"], "book": r["book"], "page": int(r["page"])} for r in csv.DictReader(io.StringIO(text))]
    if len({(r["dataset"], r["book"], r["page"]) for r in rows}) != len(rows):
        raise ValueError(f"{path} lists a page twice")
    return rows, text_sha(text)


def side_pages(rp: dict, which: str) -> list[dict]:
    """Pages for --debug or --tune: seeded Manga109 pages from a non-test split (and, for debug, a few
    OpenMantra pages). Never drawn from the frozen list's Manga109 titles."""
    c = rp[which]
    if c["manga109_split"] == rp["selection"]["manga109"]["split"]:
        raise ValueError(f"{which}: Manga109 pages must come from another split than the evaluation set")
    rng = np.random.default_rng(c["seed"])
    rows = []
    n_om = c.get("openmantra_pages", 0)
    if n_om:
        om = [p for p in load_openmantra(rp["openmantra_root"]) if p.bubbles]
        rows += [{"dataset": "openmantra", "book": om[i].book, "page": om[i].index}
                 for i in sorted(rng.choice(len(om), size=min(n_om, len(om)), replace=False))]
    cands = _split_pages(rp, c["manga109_split"])
    rows += [{"dataset": "manga109", "book": cands[i][0], "page": cands[i][1]}
             for i in sorted(rng.choice(len(cands), size=min(c["manga109_pages"], len(cands)), replace=False))]
    return rows


def resolve(rp: dict, ids: list[dict]) -> list[bc.PageRef]:
    """PageRefs (with image paths) for page ids, in the given order."""
    paths: dict[tuple, str] = {}
    if any(r["dataset"] == "openmantra" for r in ids):
        paths.update({("openmantra", p.book, p.index): p.image_path for p in load_openmantra(rp["openmantra_root"])})
    books = sorted({r["book"] for r in ids if r["dataset"] == "manga109"})
    if books:
        ds, _ = _manga109(rp)
        for b in books:
            paths.update({("manga109", b, p.index): p.image_path for p in ds.pages(b)})
    out = []
    for r in ids:
        key = (r["dataset"], r["book"], r["page"])
        if key not in paths:
            raise KeyError(f"page not found: {key}")
        out.append(bc.PageRef(r["dataset"], r["book"], r["page"], paths[key], ()))
    return out


def limit_per_dataset(ids: list[dict], n: int | None) -> list[dict]:
    if n is None:
        return ids
    if n < 1:
        raise ValueError(f"limit per dataset must be at least 1, got {n}")
    seen: Counter = Counter()
    out = []
    for r in ids:
        if seen[r["dataset"]] < n:
            out.append(r)
            seen[r["dataset"]] += 1
    return out


def imwrite(path: Path, rgb: np.ndarray, params: list | None = None) -> None:
    """cv2.imwrite of an RGB image that raises on failure (OpenCV only returns False, e.g. when the disk
    or quota is full)."""
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), params or []):
        raise OSError(f"could not write {path}")


def page_name(dataset: str, book: str, page: int) -> str:
    return f"{dataset}_{book}_{int(page):03d}"


# ---------------------------------------------------------------- one page

@dataclass
class PageInput:
    ref: bc.PageRef
    img: np.ndarray
    text_u8: np.ndarray            # refined text mask, 255 = text (what build_mask expects)
    raw: np.ndarray                # raw mask, uint8 0-255
    region_ids: list[str]          # index of each kept block in the detector's block list
    boxes: list[tuple[int, int, int, int]]
    n_sfx: int
    texts_in: list[str]
    scores_in: list[dict]
    background: list[str] = field(default_factory=list)
    box_area: list[int] = field(default_factory=list)

    @property
    def regions(self) -> list[TextRegion]:
        return [TextRegion(bbox=b) for b in self.boxes]


def prepare_page(ref: bc.PageRef, det, ocr, rp: dict, coo: list, ocr_dir: Path | None) -> PageInput:
    img = bc.load_image(ref.image_path)
    h, w = img.shape[:2]
    blocks, text, raw = det.full(ref, img)
    if text.shape != (h, w) or raw.shape != (h, w):
        raise ValueError(f"{ref.book} p{ref.index}: detector masks {text.shape}/{raw.shape} vs image {(h, w)}")
    regions = [TextRegion(bbox=bc._clip(b, w, h)) for b in blocks]
    mark_sfx(regions, coo, (h, w), rp["sfx_cover"])
    kept = [i for i, r in enumerate(regions) if not r.is_sfx and r.width > 0 and r.height > 0]
    boxes = [regions[i].bbox for i in kept]
    texts = None
    cache = ocr_dir / ref.dataset / ref.book / f"{ref.index:04d}.json" if ocr_dir else None
    if cache is not None and cache.is_file():
        c = json.loads(cache.read_text(encoding="utf-8"))
        if c.get("kept") == kept and [tuple(b) for b in c.get("boxes", [])] == boxes:
            texts = c["texts"]
    if texts is None:
        texts = read_texts(ocr, img, boxes)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_name("." + cache.name)
            tmp.write_text(json.dumps({"kept": kept, "boxes": boxes, "texts": texts}, ensure_ascii=False), encoding="utf-8")
            tmp.replace(cache)
    level = Gate.from_cfg(rp["gate"]).raw_level
    pi = PageInput(ref, img, text.astype(np.uint8) * 255, raw, [str(i) for i in kept], boxes,
                   sum(r.is_sfx for r in regions), texts, score_input(boxes, texts, raw, level))
    # background behind each region, as in the background count (text masked out, other regions excluded)
    bcfg = rp["background"]
    regs = [bc.Region(ref.dataset, ref.book, ref.index, rid, b, rect=b) for rid, b in zip(pi.region_ids, boxes)]
    valids = bc.valid_masks(regs, text, coo or [], bcfg["text_dilate_px"])
    rows = bc.classify_regions(img, regs, valids, bcfg.get("classifier") or {}, bcfg["colour_frac_max"])
    pi.background = [r["label"] for r in rows]
    pi.box_area = [int(r["box_area"]) for r in rows]
    return pi


def page_hole(mode: str, regions: list[TextRegion], text_u8: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Bool inference mask. text_u8 must be uint8 with 255 = text: build_mask tests > 127, so a bool mask
    passed in would give an empty hole."""
    m = _MODE.match(mode)
    if not m:
        raise ValueError(f"inference mask must be pixel, pixel_dil<N> or box, got {mode!r}")
    if text_u8.dtype != np.uint8:
        raise TypeError(f"text mask must be uint8 0/255, got {text_u8.dtype}")
    if mode == "box":
        return build_mask(regions, shape, mode="box", exclude_sfx=False) > 0
    return build_mask(regions, shape, mode="pixel", pixel_mask=text_u8, dilate_px=int(m.group(2) or 0),
                      exclude_sfx=False) > 0


class OutputDetector:
    """comic-text-detector on inpainted pages (not cached). Shares the input detector's model."""

    def __init__(self, det):
        self.det = det
        self.devices: Counter = Counter()

    def __call__(self, img: np.ndarray) -> tuple[list, np.ndarray]:
        if self.det.model is None:
            self.det._load_model()
        regions, _, raw = self.det.model.detect_with_raw(img)
        self.devices[self.det.model.device] += 1
        return [tuple(int(v) for v in r.bbox) for r in regions], np.asarray(raw, np.uint8)


def draw_overlay(pi: PageInput, out: np.ndarray, scores: list[dict]) -> np.ndarray:
    """input | output, regions red if the score counts them, green if not.
    Label: region id: letters in > letters out (ungated OCR letters) r<raw text-mask px on the output>."""
    a, b = pi.img.copy(), out.copy()
    for rid, box, s in zip(pi.region_ids, pi.boxes, scores):
        col = (230, 0, 0) if s["gated_out"] else (0, 170, 0)
        for im in (a, b):
            cv2.rectangle(im, box[:2], (box[2] - 1, box[3] - 1), col, 2)
        s_in = pi.scores_in[pi.region_ids.index(rid)]
        cv2.putText(b, f"{rid}:{s_in['letters_in']}>{s['letters_out']}({s['ocr_letters_out']}) r{s['raw_px_out']}",
                    (box[0], max(10, box[1] - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    return np.concatenate([a, np.full((a.shape[0], 8, 3), 255, np.uint8), b], 1)


# ---------------------------------------------------------------- run

def _modes(icfg: dict) -> list[str]:
    modes = icfg.get("inference_masks", ["pixel", "pixel_dil5", "box"])
    for m in modes:
        if not _MODE.match(m):
            raise ValueError(f"unknown inference mask {m!r}")
    return modes


def _ratio(a: float, b: float) -> float | None:
    return round(a / b, 6) if b else None


def _group(rows: list[dict], n_pages: int, per_page: bool) -> dict:
    s = {k: sum(int(r[k]) for r in rows) for k in PAGE_SUMS}
    n_reg = sum(int(r["n_regions"]) for r in rows) if per_page else len(rows)
    n_gated = sum(int(r["n_gated"] if per_page else r["gated_out"]) for r in rows)
    g = {"n_pages": n_pages, "n_regions": n_reg, **s, "n_gated": n_gated,
         "residual_ratio": _ratio(s["letters_out"], s["letters_in"]),
         "punct_ratio": _ratio(s["punct_out"], s["punct_in"]),
         "raw_ratio": _ratio(s["raw_px_out"], s["raw_px_in"]),
         "uncapped_ratio": _ratio(s["letters_out_uncapped"], s["letters_in"]),
         "ocr_ungated_ratio": _ratio(s["ocr_letters_out"], s["letters_in"]),
         "gated_share": _ratio(n_gated, n_reg)}
    if per_page:
        g["letters_out_per_page"] = _ratio(s["letters_out"], n_pages)
        g["n_pages_with_regions"] = sum(int(r["n_regions"]) > 0 for r in rows)
        g["n_letters_in_zero"] = sum(int(r["n_letters_in_zero"]) for r in rows)
    return g


def summarize(page_rows: list[dict], region_rows: list[dict]) -> dict:
    """Totals and ratios (of sums) per dataset x mask, from every page of the set; plus per background type."""
    out: dict = {}
    for dsn in sorted({r["dataset"] for r in page_rows}):
        for mode in sorted({r["inference_mask"] for r in page_rows}):
            prs = [r for r in page_rows if r["dataset"] == dsn and r["inference_mask"] == mode]
            g = _group(prs, len(prs), True)
            rrs = [r for r in region_rows if r["dataset"] == dsn and r["inference_mask"] == mode]
            g["by_background"] = {bg: _group([r for r in rrs if r["background"] == bg],
                                             len({(r["book"], r["page"]) for r in rrs if r["background"] == bg}), False)
                                  for bg in (*LABELS, "too_small") if any(r["background"] == bg for r in rrs)}
            out.setdefault(dsn, {})[mode] = g
    return out


def _peak_gpu_mb(device: str) -> float | None:
    import torch
    if device.startswith("cuda") and torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    return None


def run(icfg: dict, rp: dict, out_dir: str | Path, ids: list[dict], list_sha: str, page_source: str,
        device: str, overwrite: bool = False, det=None, ocr=None, out_det=None, overlay_dir: Path | None = None,
        config_path: str | None = None, log=print) -> dict:
    """Run one inpainting condition on the pages `ids`. det/ocr/out_det can be stubs (tests)."""
    from src.pipeline.inpaint import build_inpainter
    import torch

    t0 = time.time()
    seed = icfg.get("seed", 0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    modes = _modes(icfg)
    pred_tol = icfg.get("metrics", {}).get("pred_outside_tol", 2)
    warmup = icfg.get("warmup_runs", 0)
    gate = Gate.from_cfg(rp["gate"])
    refs = resolve(rp, ids)
    out_dir = Path(out_dir)
    clear = _check_out_dir(out_dir, overwrite)  # refuses to mix runs; checks before anything is written
    det_device = "cuda" if device.startswith("cuda") else "cpu"  # the detector knows only cuda and cpu
    det = det or bc.CachedDetector({**rp["detector"], "device": det_device}, Path(rp["cache_dir"]) / "detector",
                                   keep_raw=True)
    out_det = out_det or OutputDetector(det)
    if ocr is None:
        from src.pipeline.ocr import MangaOCR
        ocr = MangaOCR(rp["ocr"]["model"], device=device, pad=rp["ocr"]["pad"])
    inpainter, inp_record = build_inpainter(icfg["inpainter"], device)
    det_tag = det.dir.name if hasattr(det, "dir") else "stub"
    ocr_tag = f"{det_tag}_sfx{rp['sfx_cover']}_{rp['ocr']['model'].replace('/', '_')}_p{rp['ocr']['pad']}_{device}"
    ocr_dir = Path(rp["cache_dir"]) / f"ocr_{ocr_tag}"

    if clear:
        shutil.rmtree(out_dir)
    if overlay_dir is not None and (overlay_dir / "texts.tsv").is_file():
        (overlay_dir / "texts.tsv").unlink()
    out_dir.mkdir(parents=True, exist_ok=True)
    base = {"inpainting_config": config_path, "inpainter": icfg["inpainter"], "inference_masks": modes,
            "pred_outside_tol": pred_tol, "seed": seed, "warmup_runs": warmup, "real_pages": rp,
            "page_source": page_source, "page_list_sha256": list_sha, "n_pages": len(refs),
            "inpainter_record": inp_record, "detector_sha256": getattr(det, "sha", None), "detector_cache_tag": det_tag,
            "ocr_tag": ocr_tag, "resolved_device": device, "git_commit": _git_commit()}
    (out_dir / "config.yaml").write_text(yaml.safe_dump({**base, "complete": False}, sort_keys=False, allow_unicode=True))
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    page_rows, region_rows = [], []
    warmed: set = set()
    coo_cache: dict[str, dict] = {}
    m109_root = _manga109(rp)[0].root if any(r.dataset == "manga109" for r in refs) else None
    n_empty_pixel = n_with_regions = 0
    (out_dir / "outputs").mkdir(exist_ok=True)
    with open(out_dir / "per_region.csv", "w", newline="", encoding="utf-8") as fr, \
            open(out_dir / "per_page.csv", "w", newline="", encoding="utf-8") as fp, \
            open(out_dir / "outputs" / "regions.jsonl", "w", encoding="utf-8") as fj:
        wr = csv.DictWriter(fr, fieldnames=REGION_FIELDS)
        wp = csv.DictWriter(fp, fieldnames=PAGE_FIELDS)
        wr.writeheader()
        wp.writeheader()
        for k, ref in enumerate(refs):
            coo = []
            if ref.dataset == "manga109":
                if ref.book not in coo_cache:
                    coo_cache = {ref.book: load_coo_polygons(m109_root, ref.book)}
                coo = coo_cache[ref.book].get(ref.index, [])
            pi = prepare_page(ref, det, ocr, rp, coo, ocr_dir)
            shape = pi.img.shape[:2]
            regions = pi.regions
            n_with_regions += bool(regions)
            name = page_name(ref.dataset, ref.book, ref.index)
            if regions and shape not in warmed:  # TorchScript re-optimizes for each new input size
                for _ in range(warmup):
                    inpainter.inpaint(pi.img, page_hole("box", regions, pi.text_u8, shape).astype(np.uint8) * 255)
                warmed.add(shape)
            for mode in modes:
                hole = page_hole(mode, regions, pi.text_u8, shape)
                if regions and mode.startswith("pixel") and not hole.any():
                    n_empty_pixel += 1
                maxdiff, secs = 0, 0.0
                if regions:
                    t = time.perf_counter()
                    pred = inpainter.inpaint(pi.img, hole.astype(np.uint8) * 255)
                    secs = time.perf_counter() - t
                    maxdiff = _pred_outside_maxdiff(pred, pi.img, hole)
                    if maxdiff > pred_tol:
                        raise ValueError(f"{name} [{mode}]: the inpainter changed pixels outside the hole "
                                         f"(max abs diff {maxdiff} > pred_outside_tol {pred_tol})")
                    out = composite(pred, pi.img, hole)
                    out_blocks, out_raw = out_det(out)
                    texts_out = read_texts(ocr, out, pi.boxes)
                    scores = score_output(pi.boxes, texts_out, out_blocks, out_raw, gate, pi.scores_in)
                else:
                    out, texts_out, scores = pi.img, [], []
                rrows = []
                for j, rid in enumerate(pi.region_ids):
                    b = pi.boxes[j]
                    row = {"dataset": ref.dataset, "book": ref.book, "page": ref.index, "region_id": rid,
                           "inference_mask": mode, "background": pi.background[j], "box_area": pi.box_area[j],
                           "hole_px": int(hole[b[1]:b[3], b[0]:b[2]].sum()), **pi.scores_in[j], **scores[j]}
                    rrows.append(row)
                    fj.write(json.dumps({"dataset": ref.dataset, "book": ref.book, "page": ref.index, "region_id": rid,
                                         "inference_mask": mode, "box": list(b), "text_in": pi.texts_in[j],
                                         "text_out": texts_out[j]}, ensure_ascii=False) + "\n")
                wr.writerows(rrows)
                region_rows += rrows
                prow = {"dataset": ref.dataset, "book": ref.book, "page": ref.index, "inference_mask": mode,
                        "n_regions": len(rrows), "n_sfx": pi.n_sfx, "hole_px": int(hole.sum()),
                        **{s: sum(int(r[s]) for r in rrows) for s in PAGE_SUMS},
                        "n_gated": sum(r["gated_out"] for r in rrows),
                        "n_letters_in_zero": sum(r["letters_in"] == 0 for r in rrows),
                        "pred_outside_maxdiff": maxdiff, "seconds_inpaint": round(secs, 4)}
                wp.writerow(prow)
                page_rows.append(prow)
                (out_dir / "outputs" / mode).mkdir(parents=True, exist_ok=True)
                imwrite(out_dir / "outputs" / mode / f"{name}.png", out)
                if overlay_dir is not None and regions:
                    overlay_dir.mkdir(parents=True, exist_ok=True)
                    vis = draw_overlay(pi, out, scores)
                    imwrite(overlay_dir / f"{name}_{mode}.jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    tsv = overlay_dir / "texts.tsv"  # OCR strings (cv2 can't draw Japanese); results/debug only
                    new_file = not tsv.is_file()
                    with open(tsv, "a", encoding="utf-8") as ft:
                        if new_file:
                            ft.write("page\tmask\tregion\tgated\tletters_in\tletters_out\tocr_letters_out\traw_px_out\ttext_in\ttext_out\n")
                        for j, rid in enumerate(pi.region_ids):
                            sj = scores[j]
                            ft.write(f"{name}\t{mode}\t{rid}\t{sj['gated_out']}\t{pi.scores_in[j]['letters_in']}\t"
                                     f"{sj['letters_out']}\t{sj['ocr_letters_out']}\t{sj['raw_px_out']}\t"
                                     f"{pi.texts_in[j]}\t{texts_out[j]}\n")
            fr.flush()
            fp.flush()
            fj.flush()
            if (k + 1) % 25 == 0:
                log(f"  {k + 1}/{len(refs)} pages, {time.time() - t0:.0f} s")

    summary = {"run_name": out_dir.name, "page_source": page_source, "page_list_sha256": list_sha,
               "n_pages": {d: sum(r.dataset == d for r in refs) for d in DATASETS if any(r.dataset == d for r in refs)},
               "inference_masks": modes, "inpainter": inp_record, "gate": rp["gate"],
               "score": "residual_ratio = sum letters_out / sum letters_in (letters/digits after NFKC); "
                        "letters_out counts only regions where the detector finds text again (the gate), "
                        "capped at the region's own letters_in; uncapped_ratio and ocr_ungated_ratio are checks",
               "n_pages_with_regions_but_empty_pixel_hole": n_empty_pixel,
               "environment": json.loads(json.dumps(_environment(device))),  # plain types (torch.__version__ is a str subclass)
               "results": summarize(page_rows, region_rows)}
    n_pixel_modes = sum(m.startswith("pixel") for m in modes)
    if n_pixel_modes and n_with_regions and n_empty_pixel == n_with_regions * n_pixel_modes:
        raise ValueError("every pixel-mode hole was empty: the text mask did not reach build_mask as uint8 0/255")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    record = {**base, "complete": True,
              "detector_devices": {"input": dict(getattr(det, "devices", {})), "output": dict(getattr(out_det, "devices", {}))},
              "detector_cache": {"hits": getattr(det, "hits", None), "misses": getattr(det, "misses", None)},
              "peak_gpu_mb": _peak_gpu_mb(device), "seconds": round(time.time() - t0, 1),
              "environment": summary["environment"]}
    (out_dir / "config.yaml").write_text(yaml.safe_dump(record, sort_keys=False, allow_unicode=True))
    return summary


# ---------------------------------------------------------------- compare (paired page bootstrap)

# metric: (numerator column, denominator column or None = per page). Lower is better for all of them.
METRICS = {"residual_ratio": ("letters_out", "letters_in"), "punct_ratio": ("punct_out", "punct_in"),
           "raw_ratio": ("raw_px_out", "raw_px_in"), "gated_share": ("n_gated", "n_regions"),
           "letters_out_per_page": ("letters_out", None)}
MATCH_KEYS = ("page_list_sha256", "detector_sha256", "detector_cache_tag", "ocr_tag", "inference_masks")


class RealRun:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.name = self.path.name
        self.config = yaml.safe_load((self.path / "config.yaml").read_text())
        if not self.config.get("complete"):
            raise ValueError(f"{self.path} is not a complete run (config.yaml complete: false)")
        self.summary = json.loads((self.path / "summary.json").read_text())

        def read(f):
            with open(self.path / f, newline="", encoding="utf-8") as fh:
                return list(csv.DictReader(fh))
        self.pages = {(r["dataset"], r["book"], r["page"], r["inference_mask"]): r for r in read("per_page.csv")}
        self.regions = {(r["dataset"], r["book"], r["page"], r["region_id"], r["inference_mask"]): r
                        for r in read("per_region.csv")}


def check_compatible(runs: list[RealRun]) -> None:
    if len(runs) < 2:
        raise ValueError("need at least two runs to compare")
    if len({r.name for r in runs}) != len(runs):
        raise ValueError("run names must differ")
    ref = runs[0]
    for r in runs[1:]:
        for k in MATCH_KEYS:
            if r.config.get(k) != ref.config.get(k):
                raise ValueError(f"{k} differs: {ref.name} {ref.config.get(k)!r}, {r.name} {r.config.get(k)!r}")
        if r.config["real_pages"].get("gate") != ref.config["real_pages"].get("gate") or \
                r.config["real_pages"].get("ocr") != ref.config["real_pages"].get("ocr"):
            raise ValueError(f"gate or OCR settings differ between {ref.name} and {r.name}")
        devs = [{side: sorted(d) for side, d in (x.config.get("detector_devices") or {}).items()} for x in (ref, r)]
        if devs[0] != devs[1]:  # the detector falls back to CPU if CUDA fails at load; the cache tag can't show that
            raise ValueError(f"detector devices differ: {ref.name} {devs[0]}, {r.name} {devs[1]}")
        for k in ("device", "gpu"):
            a, b = ref.summary["environment"].get(k), r.summary["environment"].get(k)
            if a != b:
                raise ValueError(f"{k} differs: {ref.name} ran on {a!r}, {r.name} on {b!r} (CLAUDE.md: same hardware)")
        if set(r.pages) != set(ref.pages) or set(r.regions) != set(ref.regions):
            raise ValueError(f"{r.name} and {ref.name} cover different pages or regions")
        for key, row in r.pages.items():
            if row["hole_px"] != ref.pages[key]["hole_px"] or row["letters_in"] != ref.pages[key]["letters_in"]:
                raise ValueError(f"{key}: hole_px or letters_in differs between {r.name} and {ref.name}")
        for key, row in r.regions.items():
            o = ref.regions[key]
            for c in ("hole_px", "background", "letters_in", "punct_in", "raw_px_in"):
                if row[c] != o[c]:
                    raise ValueError(f"{key}: {c} differs between {r.name} and {ref.name}")


def _ratio_reps(num: np.ndarray, den: np.ndarray | None, W: np.ndarray) -> tuple[float | None, np.ndarray]:
    with np.errstate(invalid="ignore", divide="ignore"):
        if den is None:
            return float(num.mean()), (W @ num) / W.sum(1)
        point = float(num.sum() / den.sum()) if den.sum() else None
        return point, (W @ num) / (W @ den)


def _arrays(run: RealRun, pages: list[tuple], mode: str, bg: str | None) -> dict[str, np.ndarray]:
    """Per-page totals for one mask, over every page of the set (pages without regions give 0)."""
    cols = {"letters_out", "letters_in", "punct_out", "punct_in", "raw_px_out", "raw_px_in", "n_gated", "n_regions"}
    if bg is None:
        return {c: np.array([float(run.pages[(*p, mode)][c]) for p in pages]) for c in cols}
    idx = {p: i for i, p in enumerate(pages)}
    out = {c: np.zeros(len(pages)) for c in cols}
    for (d, b, pg, _rid, m), r in run.regions.items():
        if m != mode or r["background"] != bg or (d, b, pg) not in idx:
            continue
        i = idx[(d, b, pg)]
        for c in cols - {"n_gated", "n_regions"}:
            out[c][i] += float(r[c])
        out["n_gated"][i] += float(r["gated_out"])
        out["n_regions"][i] += 1
    return out


def compare(run_paths: list[str | Path], out_dir: str | Path, n_boot: int = 10_000, seed: int = 0,
            overwrite: bool = False) -> dict:
    runs = [RealRun(p) for p in run_paths]
    check_compatible(runs)
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{out_dir} already holds results; pass --overwrite")
        if not (out_dir / "config.yaml").is_file():
            raise FileExistsError(f"{out_dir} has no config.yaml; refusing to clear it")
        for f in ("table.csv", "comparisons.csv", "summary.json", "config.yaml"):
            (out_dir / f).unlink(missing_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump({"runs": [str(r.path) for r in runs], "n_boot": n_boot,
                                                         "seed": seed}, sort_keys=False))
    ref = runs[0]
    modes = ref.config["inference_masks"]
    table, comps, sizes = [], [], {}
    for dsn in sorted({k[0] for k in ref.pages}):
        pages = sorted({k[:3] for k in ref.pages if k[0] == dsn})
        W = cluster_weights(pages, [dsn] * len(pages), n_boot, seed)  # one stratum: the page is the unit
        bgs = [None] + [b for b in (*LABELS, "too_small") if any(r["background"] == b and k[0] == dsn
                                                                  for k, r in ref.regions.items())]
        for bg in bgs:
            gname = bg or "all"
            est: dict = {}
            for run in runs:
                for mode in modes:
                    arr = _arrays(run, pages, mode, bg)
                    n_pages_bg = int((arr["n_regions"] > 0).sum())
                    sizes[(dsn, gname)] = {"n_pages": len(pages) if bg is None else n_pages_bg,
                                           "n_regions": int(arr["n_regions"].sum())}
                    for metric, (num, den) in METRICS.items():
                        if bg is not None and den is None:
                            continue  # per page only for the whole dataset
                        point, reps = _ratio_reps(arr[num], arr[den] if den else None, W)
                        can_vary = n_pages_bg >= 2 if bg is not None else len(pages) >= 2
                        lo, hi = interval(reps) if can_vary and point is not None else (None, None)
                        est[(run.name, mode, metric)] = (point, reps, can_vary)
                        table.append({"run": run.name, "inference_mask": mode, "dataset": dsn, "background": gname,
                                      "metric": metric, **sizes[(dsn, gname)], "estimate": point,
                                      "ci_low": lo, "ci_high": hi})

            def add(kind, a, b, run_name, mode_name, ka, kb, metric):
                (pa, ra, va), (pb, rb, vb) = est[ka], est[kb]
                d = None if pa is None or pb is None else pb - pa
                with np.errstate(invalid="ignore"):  # inf - inf in sparse groups; interval() then gives None
                    dreps = rb - ra
                lo, hi = interval(dreps) if va and vb and d is not None else (None, None)
                excl = None if lo is None else not (lo <= 0 <= hi)  # None: no interval (blank, as in compare.py)
                comps.append({"kind": kind, "a": a, "b": b, "run": run_name, "inference_mask": mode_name,
                              "dataset": dsn, "background": gname, "metric": metric, "a_estimate": pa,
                              "b_estimate": pb, "diff": d, "ci_low": lo, "ci_high": hi, "excludes_zero": excl,
                              "favours": ("a" if lo > 0 else "b") if excl else ""})  # lower is better

            for metric in METRICS:
                if (ref.name, modes[0], metric) not in est:
                    continue
                for mode in modes:
                    for ra_, rb_ in combinations(runs, 2):
                        add("run", ra_.name, rb_.name, "", mode, (ra_.name, mode, metric), (rb_.name, mode, metric), metric)
                for run in runs:
                    for ma, mb in combinations(modes, 2):
                        add("mask", ma, mb, run.name, "", (run.name, ma, metric), (run.name, mb, metric), metric)

    def write(fname, rows):
        with open(out_dir / fname, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows({k: ("" if v is None else v) for k, v in r.items()} for r in rows)
    write("table.csv", table)
    write("comparisons.csv", comps)
    summary = {"runs": [{"name": r.name, "inpainter": r.config["inpainter_record"], "device": r.summary["environment"].get("device"),
                         "gpu": r.summary["environment"].get("gpu"), "commit": r.config.get("git_commit"),
                         "max_pred_outside_maxdiff": max(int(p["pred_outside_maxdiff"]) for p in r.pages.values())}
                        for r in runs],
               "page_list_sha256": ref.config["page_list_sha256"], "n_boot": n_boot, "seed": seed,
               "groups": {f"{d}/{g}": s for (d, g), s in sorted(sizes.items())},
               "method": "paired bootstrap over pages, one stratum per dataset (OpenMantra and Manga109 separately); "
                         "ratios of sums recomputed per replicate; no interval where fewer than 2 pages hold the group "
                         "or a replicate has a zero denominator; diff = b - a, lower is better for every metric"}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------- hand-check (blind)

CODES = ("0", "t", "m", "x")  # clean, readable leftover text, marks/fragments, unclear
TILE = 220     # px per half tile: a 450 px tall box keeps furigana a few px wide
CONTEXT = 24
SHEET_COLS, SHEET_ROWS = 4, 6


def _region_lookup(run_dir: Path) -> dict[tuple, dict]:
    out = {}
    with open(run_dir / "outputs" / "regions.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[(r["dataset"], r["book"], str(r["page"]), r["region_id"], r["inference_mask"])] = r
    return out


def _pair_tile(inp: np.ndarray, out: np.ndarray, box, tile_id: int) -> np.ndarray:
    x0, y0, x1, y1 = box
    h, w = inp.shape[:2]
    cx0, cy0, cx1, cy1 = max(0, x0 - CONTEXT), max(0, y0 - CONTEXT), min(w, x1 + CONTEXT), min(h, y1 + CONTEXT)
    parts = []
    for im in (inp, out):
        t = im[cy0:cy1, cx0:cx1].copy()
        cv2.rectangle(t, (x0 - cx0, y0 - cy0), (x1 - cx0 - 1, y1 - cy0 - 1), (255, 0, 0), 1)
        s = TILE / max(t.shape[:2])
        t = cv2.resize(t, (max(1, round(t.shape[1] * s)), max(1, round(t.shape[0] * s))),
                       interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST)
        cell = np.full((TILE, TILE, 3), 255, np.uint8)
        cell[:t.shape[0], :t.shape[1]] = t
        parts.append(cell)
    body = np.concatenate([parts[0], np.full((TILE, 4, 3), 200, np.uint8), parts[1]], 1)
    head = np.full((20, body.shape[1], 3), 255, np.uint8)
    cv2.putText(head, str(tile_id), (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return np.concatenate([head, body, np.full((6, body.shape[1], 3), 255, np.uint8)], 0)


def check_make(rp: dict, run_dirs: list[Path], out: Path, n_per_dataset: int = 10, seed: int = 0,
               overwrite: bool = False) -> dict:
    """Blind sheet: n pages per dataset from the frozen list, each at one run x mask combo (cycled over
    all combos), every scored region as input | output. Neither the sheet nor labels.csv shows the run,
    mask, score or OCR; key.json maps tile ids back."""
    runs = [RealRun(p) for p in run_dirs]
    if len(runs) >= 2:
        check_compatible(runs)  # same pages, regions, holes, detector, gate; distinct names (check score keys on them)
    modes = runs[0].config["inference_masks"]
    ids, list_sha = read_list(rp["page_list"])
    for r in runs:
        if r.config.get("page_list_sha256") != list_sha:
            raise ValueError(f"{r.name} was not run on {rp['page_list']} (page-list SHA-256 differs; a smoke or debug run?)")
    seen = {(r["dataset"], r["book"], r["page"]) for r in side_pages(rp, "debug")}
    rng = np.random.default_rng(seed)
    combos = [(r, m) for r in range(len(runs)) for m in modes]
    combo_order = [combos[i] for i in rng.permutation(len(combos))]
    chosen, assign = [], {}
    for d_i, dsn in enumerate(DATASETS):
        cands = [(r["dataset"], r["book"], str(r["page"])) for r in ids if r["dataset"] == dsn
                 and (r["dataset"], r["book"], r["page"]) not in seen
                 and int(runs[0].pages[(r["dataset"], r["book"], str(r["page"]), modes[0])]["n_regions"]) > 0]
        pick = [cands[i] for i in sorted(rng.choice(len(cands), size=min(n_per_dataset, len(cands)), replace=False))]
        # combos cycle within each dataset, the second dataset starting where the first stopped,
        # so every combo appears on both datasets once there are at least as many pages as combos
        for j, i in enumerate(rng.permutation(len(pick))):
            assign[pick[i]] = combo_order[(j + d_i * n_per_dataset) % len(combo_order)]
        chosen += pick
    # every file needed, before anything is written (outputs live on Explorer; copy these to the Mac)
    needed = [r.path / "outputs" / "regions.jsonl" for r in runs]
    needed += [runs[ri].path / "outputs" / mode / f"{page_name(pg[0], pg[1], int(pg[2]))}.png"
               for pg, (ri, mode) in assign.items()]
    missing = [str(x) for x in needed if not x.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} files missing (copy them from Explorer first):\n  " + "\n  ".join(missing))
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{out} is not empty; pass --overwrite")
        for f in [*out.glob("sheet_*.jpg"), out / "labels.csv", out / "key.json"]:
            f.unlink(missing_ok=True)  # no stale sheets from an earlier, larger sample
    out.mkdir(parents=True, exist_ok=True)
    refs = {(p.dataset, p.book, str(p.index)): p for p in resolve(rp, [{"dataset": d, "book": b, "page": int(pg)}
                                                                        for d, b, pg in chosen])}
    lookups = [_region_lookup(r.path) for r in runs]
    items = []
    for page in chosen:
        ri, mode = assign[page]
        rids = sorted({k[3] for k in runs[ri].regions if k[:3] == page and k[4] == mode}, key=int)
        items += [(page, ri, mode, rid) for rid in rids]
    # shuffled, so one page's regions (all at one combo) don't sit together on the sheet
    items = [items[i] for i in rng.permutation(len(items))]
    imgs: dict = {}
    tiles, key, labels = [], {}, []
    for tid, (page, ri, mode, rid) in enumerate(items, 1):
        if (page, ri, mode) not in imgs:
            png = runs[ri].path / "outputs" / mode / f"{page_name(page[0], page[1], int(page[2]))}.png"
            imgs[(page, ri, mode)] = (bc.load_image(refs[page].image_path), bc.load_image(str(png)))
        inp, outp = imgs[(page, ri, mode)]
        tiles.append(_pair_tile(inp, outp, lookups[ri][(*page, rid, mode)]["box"], tid))
        key[str(tid)] = {"run": runs[ri].name, "inference_mask": mode, "dataset": page[0], "book": page[1],
                         "page": page[2], "region_id": rid}
        labels.append({"tile_id": tid, "label": ""})
    if not tiles:
        raise ValueError("no regions to put on the sheet")
    per_sheet = SHEET_COLS * SHEET_ROWS
    for s_ in range(0, len(tiles), per_sheet):
        chunk = tiles[s_:s_ + per_sheet]
        while len(chunk) % SHEET_COLS:
            chunk.append(np.full_like(chunk[0], 255))
        grid = np.concatenate([np.concatenate(chunk[r:r + SHEET_COLS], 1) for r in range(0, len(chunk), SHEET_COLS)], 0)
        imwrite(out / f"sheet_{s_ // per_sheet + 1:02d}.jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["tile_id", "label"])
        w.writeheader()
        w.writerows(labels)
    (out / "key.json").write_text(json.dumps({"runs": [str(r.path) for r in runs], "seed": seed, "tiles": key},
                                             indent=1) + "\n", encoding="utf-8")
    return {"n_pages": len(chosen), "n_tiles": len(tiles),
            "combos": Counter(f"{runs[ri].name}/{m}" for ri, m in assign.values())}


def check_score(sheet_dir: Path, out_json: Path) -> dict:
    """Join the labels with the score: recall P(flagged | t) and P(letters_out > 0 | t), P(flagged | t or m),
    false flags P(flagged | 0); overall and by dataset, run and mask. labels.csv must cover key.json exactly."""
    key = json.loads((sheet_dir / "key.json").read_text())
    runs = {Path(p).name: RealRun(p) for p in key["runs"]}
    with open(sheet_dir / "labels.csv", newline="", encoding="utf-8") as f:
        raw_rows = [(r["tile_id"].strip(), (r["label"] or "").strip().lower()) for r in csv.DictReader(f)]
    ids = [t for t, _ in raw_rows]
    dup = sorted({t for t in ids if ids.count(t) > 1})
    if dup:
        raise ValueError(f"labels.csv lists tile ids more than once: {dup[:10]}")
    if set(ids) != set(key["tiles"]):
        gone, extra = sorted(set(key["tiles"]) - set(ids), key=int), sorted(set(ids) - set(key["tiles"]))
        raise ValueError(f"labels.csv doesn't match key.json: {len(gone)} tiles missing (e.g. {gone[:5]}), "
                         f"{len(extra)} unknown ids (e.g. {extra[:5]})")
    labels = dict(raw_rows)
    bad = sorted({v for v in labels.values() if v not in CODES})
    if bad:
        raise ValueError(f"labels must be one of {CODES}; found {bad} (blank = not labeled yet)")
    rows = []
    for tid, lab in labels.items():
        k = key["tiles"][tid]
        r = runs[k["run"]].regions[(k["dataset"], k["book"], k["page"], k["region_id"], k["inference_mask"])]
        rows.append({"label": lab, "run": k["run"], "inference_mask": k["inference_mask"], "dataset": k["dataset"],
                     "flagged": int(r["gated_out"]), "letters_out": int(r["letters_out"]),
                     "ocr_letters_out": int(r["ocr_letters_out"]), "raw_px_out": int(r["raw_px_out"])})

    def rate(sel, hit=lambda r: r["flagged"]):
        k, n = sum(bool(hit(r)) for r in sel), len(sel)
        lo, hi = bc.wilson(k, n)
        return {"k": k, "n": n, "rate": round(k / n, 4) if n else None,
                "wilson95": [round(lo, 4), round(hi, 4)] if n else None}

    def block(rs):
        return {"counts": dict(Counter(r["label"] for r in rs)),
                "recall_t": rate([r for r in rs if r["label"] == "t"]),
                # the headline's own undercount: flagged regions can still add 0 letters (OCR read none, or the cap)
                "recall_t_letters": rate([r for r in rs if r["label"] == "t"], lambda r: r["letters_out"] > 0),
                "recall_t_or_m": rate([r for r in rs if r["label"] in ("t", "m")]),
                "false_flag_0": rate([r for r in rs if r["label"] == "0"])}
    res = {"n_tiles": len(rows), **block(rows),
           "by_dataset": {d: block([r for r in rows if r["dataset"] == d]) for d in sorted({r["dataset"] for r in rows})},
           "by_run": {n: block([r for r in rows if r["run"] == n]) for n in sorted({r["run"] for r in rows})},
           "by_mask": {m: block([r for r in rows if r["inference_mask"] == m])
                       for m in sorted({r["inference_mask"] for r in rows})},
           "labels": "0 clean, t readable leftover text, m marks/fragments, x unclear (x excluded from every rate)",
           "design": "blind: run, mask, flag and OCR hidden from the sheet and labels.csv; input | output tiles"}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return res


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze", help="draw the real-page set and write the page list")
    f.add_argument("--real-config", default=DEFAULT_CONFIG)
    f.add_argument("--force", action="store_true", help="overwrite an existing, different page list")
    r = sub.add_parser("run", help="one inpainting condition on real pages")
    r.add_argument("--config", required=True, help="inpainting config, e.g. configs/inpainting/big_lama.yaml")
    r.add_argument("--real-config", default=DEFAULT_CONFIG)
    r.add_argument("--run-name", default=None, help="default: <config stem>_real (+ _debug / _tune)")
    r.add_argument("--out-dir", default=None)
    r.add_argument("--device", default=None, help="auto | cpu | mps | cuda (overrides the inpainting config)")
    r.add_argument("--limit-per-dataset", type=int, default=None, help="first N pages of each dataset only")
    r.add_argument("--overlays", default=None, help="write input | output overlays here (results/debug/ only)")
    r.add_argument("--overwrite", action="store_true")
    g = r.add_mutually_exclusive_group()
    g.add_argument("--debug", action="store_true", help="CPU, 3 Manga109 train pages + 2 OpenMantra pages, overlays")
    g.add_argument("--tune", action="store_true", help="gate check on Manga109 train pages (plan step 4), overlays")
    c = sub.add_parser("compare", help="paired page bootstrap between runs and inference masks")
    c.add_argument("--runs", nargs="+", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--n-boot", type=int, default=10_000)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--overwrite", action="store_true")
    c.add_argument("--debug", action="store_true", help="200 replicates, into <out>_debug")
    k = sub.add_parser("check", help="blind hand-check of the score")
    ks = k.add_subparsers(dest="check_cmd", required=True)
    km = ks.add_parser("make")
    km.add_argument("--runs", nargs="+", required=True)
    km.add_argument("--real-config", default=DEFAULT_CONFIG)
    km.add_argument("--out", default="results/debug/real_pages_check")
    km.add_argument("--n-per-dataset", type=int, default=10)
    km.add_argument("--seed", type=int, default=0)
    km.add_argument("--overwrite", action="store_true")
    kc = ks.add_parser("score")
    kc.add_argument("--sheet", default="results/debug/real_pages_check")
    kc.add_argument("--out", default="results/inpainting/stage1_real/hand_check.json")
    args = ap.parse_args(argv)

    handler = logging.StreamHandler()
    handler.setLevel(logging.WARNING)
    logging.basicConfig(handlers=[handler], level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.cmd == "freeze":
        rp = load_config(args.real_config)
        text = list_text(freeze(rp))
        path = Path(rp["page_list"])
        if path.is_file() and path.read_text(encoding="utf-8") != text and not args.force:
            raise FileExistsError(f"{path} exists and differs from a fresh draw; pass --force to replace it")
        path.write_text(text, encoding="utf-8")
        rows, sha = read_list(path)
        print(f"{len(rows)} pages {dict(Counter(r['dataset'] for r in rows))} -> {path} (sha256 {sha[:12]})")
        return
    if args.cmd == "compare":
        out = args.out.rstrip("/")
        if args.debug and not out.endswith("_debug"):
            out += "_debug"
        s = compare(args.runs, out, min(args.n_boot, 200) if args.debug else args.n_boot, args.seed,
                    overwrite=args.overwrite or args.debug)
        print(f"compared {[r['name'] for r in s['runs']]} -> {out}")
        return
    if args.cmd == "check":
        if args.check_cmd == "make":
            res = check_make(load_config(args.real_config), [Path(p) for p in args.runs], Path(args.out),
                             args.n_per_dataset, args.seed, args.overwrite)
            print(json.dumps(res, default=dict), f"-> {args.out} (fill in labels.csv: {'/'.join(CODES)})")
        else:
            res = check_score(Path(args.sheet), Path(args.out))
            print(json.dumps({k: res[k] for k in ("n_tiles", "counts", "recall_t", "false_flag_0")}))
        return

    from src.pipeline.device import resolve_device
    rp = load_config(args.real_config)
    icfg = yaml.safe_load(Path(args.config).read_text())
    if args.device:
        icfg["device"] = args.device
    stem = Path(args.config).stem
    if args.debug or args.tune:
        which = "debug" if args.debug else "tune"
        ids = side_pages(rp, which)
        sha, source = text_sha(list_text(ids)), which
        run_name = args.run_name or f"{stem}{rp['out_suffix']}_{which}"
        overlays = Path(args.overlays) if args.overlays else Path("results/debug/real_pages") / run_name
        if args.debug:
            icfg["device"] = "cpu"
    else:
        ids, sha = read_list(rp["page_list"])
        source = str(rp["page_list"])
        run_name = args.run_name or f"{stem}{rp['out_suffix']}"
        overlays = Path(args.overlays) if args.overlays else None
    if args.limit_per_dataset is not None:
        # a limited run records the SHA of the pages it actually ran, so it can't pass for a run on the
        # whole frozen list (check make, compare); the source still names the list it was cut from
        ids = limit_per_dataset(ids, args.limit_per_dataset)
        sha, source = text_sha(list_text(ids)), f"{source} (first {args.limit_per_dataset} per dataset)"
    device = resolve_device(icfg.get("device", "auto"))
    out_dir = Path(args.out_dir) if args.out_dir else Path("results/inpainting") / run_name
    overwrite = args.overwrite or ((args.debug or args.tune) and out_dir.name.endswith(("_debug", "_tune")))
    s = run(icfg, rp, out_dir, ids, sha, source, device, overwrite=overwrite, overlay_dir=overlays,
            config_path=args.config)
    print(f"{sum(s['n_pages'].values())} pages, device={s['environment']['device']} -> {out_dir}")
    for dsn, res in s["results"].items():
        for mode, gr in res.items():
            print(f"  {dsn:10s} {mode:11s} letters {gr['letters_out']}/{gr['letters_in']} "
                  f"(ratio {gr['residual_ratio']}), gated {gr['n_gated']}/{gr['n_regions']}, raw ratio {gr['raw_ratio']}")


if __name__ == "__main__":
    main()
