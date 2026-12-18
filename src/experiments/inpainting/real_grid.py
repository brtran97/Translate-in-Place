"""Real-page figure of text removal (Exp. 1, report figure F3): the same real regions after each run.

One row per chosen region at one inference mask:
    input (hole in red, scored region in blue) | each run's output, with "letters left / letters in" under it.
Nothing is rerun: counts come from each real_pages run's per_region.csv, boxes from outputs/regions.jsonl,
pixels from outputs/<mask>/<page>.png. The hole is rebuilt with real_pages.page_hole from every region box
of the page and, for pixel masks, the detector's cached text mask (<cache_dir>/detector/<detector_cache_tag>/
<dataset>/<book>/<page:04d>.npz); its size must equal per_page.csv's and per_region.csv's hole_px. Those
files are gitignored and, for the report runs, live on Explorer, so the work is split in two:

  select   reads only the runs' per_region.csv (tracked), applies the selection rule and writes
           <name>.selection.json and <name>.needed.txt: every untracked file `build` will read, one per
           line, ready for `rsync --files-from` (detector cache files only for non-box rows).
  build    checks that the runs still match the selection and that every needed file is present, then
           draws <name>.png and its <name>.json sidecar (command, rule, rows, pins, credit).

Selection rule (decision log E1-50), on one dataset (default OpenMantra):
  1. per inference mask, in --masks order: the --top regions with the largest positive gap
     letters_out(A) - letters_out(B) for the --gap pair A,B; ties by letters_in (more first), then by
     (book, page, region id) as integers;
  2. per inference mask: --random regions drawn with --seed among regions with letters_in > 0
     (candidates sorted by (book, page, region id) first);
  3. at most one region per page across the whole figure; rows are filled in the order
     gap rows of every mask, then random rows of every mask, skipping any region whose page is taken.
Rule 1 favours B by construction; the sidecar also records, per mask, how many regions favour each side.

The figure holds pages of licensed datasets, so every output must be gitignored (git check-ignore;
default results/debug/real_grid/). No OCR text appears in the figure or the sidecar.

Usage:
    python -m src.experiments.inpainting.real_grid select --name f3_real_pages
    rsync -rtk --files-from=results/debug/real_grid/f3_real_pages.needed.txt xfer:<explorer clone>/ ./
        # -k: Explorer's data/ is a symlink; no -a, which would copy Explorer's setgid bit onto local folders;
        # dry-run first with -n
    python -m src.experiments.inpainting.real_grid build --name f3_real_pages
    python -m src.experiments.inpainting.real_grid select --debug --runs results/inpainting/{a,b,c}_real_debug \\
        --gap b_real_debug,c_real_debug        # one row per category; the frozen page list isn't required
Plan: plans/2026-12-17-real-page-grid.md (local).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.experiments.inpainting import background_count as bc
from src.experiments.inpainting.qual_grid import BG, INK, _fit, _interp, _wrap, check_output_path, font_path, \
    outlined, square_crop
from src.experiments.inpainting.real_pages import DATASETS, DEFAULT_CONFIG, RealRun, check_compatible, load_config, \
    page_hole, page_name, read_list, resolve
from src.experiments.inpainting.run_eval import _MODE, _git_commit
from src.pipeline.types import TextRegion

DEFAULT_RUNS = tuple(f"results/inpainting/{n}" for n in ("big_lama_real", "c3_real", "c4_real"))
DEFAULT_GAP = ("c3_real", "c4_real")
RUN_LABELS = {"big_lama_real": "C1 big-lama", "c3_real": "C3 random holes", "c4_real": "C4 text holes"}
DEFAULT_OUT_DIR = Path("results/debug/real_grid")
DEFAULT_MASKS = ("pixel", "box")
MIN_TILE = 32
CREDITS = {
    "openmantra": "Pages from OpenMantra (Hinami et al., AAAI 2021), CC BY-NC 4.0; cropped and inpainted.",
    "manga109": "Manga109 pixels: credit each title's author (\"courtesy of [Author]\") and cite Manga109.",
}
SCORED_RGB = (0, 110, 240)   # the scored region's box: medium blue, legible on dark fill and panel borders
SCORED_GAP_PX = 3            # drawn this far outside the box (tile px), clear of the red hole ring (1 px outside)
OUTLINE_NOTE = ("Red: the hole (every region on the page is inpainted). Tight-mask rows: the detector's text mask "
                "(dilated where labelled); box rows: the detector's boxes. Blue: the scored region.")


def mask_label(mode: str) -> str:
    """Row label for an inference mask: tight mask, dilated <N> px, box mask."""
    m = _MODE.match(mode)
    if not m:
        raise ValueError(f"inference mask must be pixel, pixel_dil<N> or box, got {mode!r}")
    if mode == "box":
        return "box mask"
    return f"dilated {m.group(2)} px" if m.group(2) else "tight mask"


# --------------------------------------------------------------------------- selection

def _key_sort(k: tuple) -> tuple:
    """(book, page, region id) with page and id as integers: "2" sorts before "10"."""
    _, book, page, rid, _ = k
    return book, int(page), int(rid)


@dataclass
class Row:
    reason: str        # "gap" or "random"
    key: tuple         # (dataset, book, page, region_id, mask), strings as in per_region.csv

    @property
    def page(self) -> tuple:
        return self.key[:3]

    @property
    def mask(self) -> str:
        return self.key[4]


def select_rows(regions: dict[str, dict[tuple, dict]], gap: tuple[str, str], dataset: str, masks: list[str],
                top: int, random_n: int, seed: int) -> list[Row]:
    """The selection rule (module docstring). `regions[run]` maps (dataset, book, page, region_id, mask)
    to a per_region.csv row (strings)."""
    if top < 0 or random_n < 0:
        raise ValueError("--top and --random must be >= 0")
    a, b = gap
    for name in gap:
        if name not in regions:
            raise ValueError(f"--gap names {name!r}, not one of the runs ({', '.join(regions)})")
    ref = regions[a]
    used_pages: set[tuple] = set()
    rows: list[Row] = []

    def letters(run: str, k: tuple, col: str = "letters_out") -> int:
        return int(regions[run][k][col])

    for mask in masks:
        keys = [k for k in ref if k[0] == dataset and k[4] == mask]
        if not keys:
            raise ValueError(f"no {dataset} regions with the {mask!r} mask in the runs")
        ranked = sorted((k for k in keys if letters(a, k) - letters(b, k) > 0),
                        key=lambda k: (-(letters(a, k) - letters(b, k)), -letters(a, k, "letters_in"), _key_sort(k)))
        n = 0
        for k in ranked:
            if n == top:
                break
            if k[:3] in used_pages:
                continue
            rows.append(Row("gap", k))
            used_pages.add(k[:3])
            n += 1
    rng = np.random.default_rng(seed)
    for mask in masks:
        cands = sorted((k for k in ref if k[0] == dataset and k[4] == mask and letters(a, k, "letters_in") > 0),
                       key=_key_sort)
        for _ in range(random_n):
            pool = [k for k in cands if k[:3] not in used_pages]
            if not pool:
                break
            k = pool[int(rng.integers(len(pool)))]
            rows.append(Row("random", k))
            used_pages.add(k[:3])
    return rows


def asymmetry(regions: dict[str, dict[tuple, dict]], gap: tuple[str, str], dataset: str, masks: list[str]) -> dict:
    """Per mask: regions where A leaves more letters than B, fewer, the same, and the total."""
    a, b = gap
    out = {}
    for mask in masks:
        keys = [k for k in regions[a] if k[0] == dataset and k[4] == mask]
        d = [int(regions[a][k]["letters_out"]) - int(regions[b][k]["letters_out"]) for k in keys]
        out[mask] = {f"{b}_fewer": sum(x > 0 for x in d), f"{a}_fewer": sum(x < 0 for x in d),
                     "equal": sum(x == 0 for x in d), "regions": len(d)}
    return out


def display_order(rows: list[Row], masks: list[str]) -> list[Row]:
    """Rows grouped by mask (in --masks order), gap rows before random rows."""
    return sorted(rows, key=lambda r: (masks.index(r.mask), r.reason != "gap"))


# --------------------------------------------------------------------------- runs and files

def _rel(p: Path) -> str:
    """Repo-relative when the path is under the working directory (as rsync --files-from wants), else absolute."""
    p = Path(os.path.abspath(p))
    try:
        return p.relative_to(Path.cwd()).as_posix()
    except ValueError:
        return p.as_posix()


def output_png(run: RealRun, row_key: tuple) -> Path:
    dataset, book, page, _, mask = row_key
    return run.path / "outputs" / mask / f"{page_name(dataset, book, int(page))}.png"


def cache_file(rp: dict, run: RealRun, row_key: tuple) -> Path:
    """The detector cache file the run read for this page (CachedDetector's layout: 4-digit page). The folder
    comes from the real-page config in use, like the page images; the run's detector_cache_tag says which
    cache it read."""
    dataset, book, page, _, _ = row_key
    return (Path(rp["cache_dir"]) / "detector" / run.config["detector_cache_tag"]
            / dataset / book / f"{int(page):04d}.npz")


def needed_files(rp: dict, runs: list[RealRun], rows: list[Row]) -> list[str]:
    files = {_rel(r.path / "outputs" / "regions.jsonl") for r in runs}
    files |= {_rel(output_png(r, row.key)) for r in runs for row in rows}
    files |= {_rel(cache_file(rp, runs[0], row.key)) for row in rows if row.mask != "box"}  # box holes need no text mask
    return sorted(files)


def load_checked_runs(paths: list[str], rp: dict, frozen: bool) -> list[RealRun]:
    runs = [RealRun(p) for p in paths]
    check_compatible(runs)  # same pages, regions, holes, detector, gate, hardware; distinct names
    if frozen:
        _, sha = read_list(rp["page_list"])
        for r in runs:
            if r.config.get("page_list_sha256") != sha:
                raise ValueError(f"{r.name} was not run on the frozen page list {rp['page_list']} "
                                 f"(page-list SHA-256 differs; a smoke or debug run? use --debug)")
    return runs


def _run_record(r: RealRun) -> dict:
    return {"name": r.name, "path": _rel(r.path), "inpainter": (r.config.get("inpainter_record") or {}).get("name"),
            "sha256": (r.config.get("inpainter_record") or {}).get("sha256"),
            "page_list_sha256": r.config.get("page_list_sha256"),
            "detector_cache_tag": r.config.get("detector_cache_tag")}


def _row_record(row: Row, runs: list[RealRun]) -> dict:
    dataset, book, page, rid, mask = row.key
    return {"reason": row.reason, "dataset": dataset, "book": book, "page": int(page), "region_id": rid,
            "inference_mask": mask, "letters_in": int(runs[0].regions[row.key]["letters_in"]),
            "letters_out": {r.name: int(r.regions[row.key]["letters_out"]) for r in runs}}


def _paths(out_dir: Path, name: str) -> dict[str, Path]:
    return {k: out_dir / f"{name}{suffix}" for k, suffix in
            (("selection", ".selection.json"), ("needed", ".needed.txt"), ("png", ".png"), ("sidecar", ".json"))}


def rule_text(gap: tuple[str, str], dataset: str, masks: list[str], top: int, random_n: int, seed: int) -> str:
    a, b = gap
    return (f"{dataset}; per mask ({', '.join(masks)}): the {top} regions with the largest positive "
            f"letters_out({a}) - letters_out({b}) (ties: more letters_in, then book, page, region), then "
            f"{random_n} seed-{seed} random region(s) with letters_in > 0; at most one region per page")


# --------------------------------------------------------------------------- select

def cmd_select(args: argparse.Namespace, argv: list[str]) -> dict[str, Path]:
    rp = load_config(args.config)
    runs = load_checked_runs(args.runs, rp, frozen=not args.debug)
    gap = tuple(x.strip() for x in args.gap.split(","))
    if len(gap) != 2 or gap[0] == gap[1]:
        raise ValueError(f"--gap needs two different run names A,B, got {args.gap!r}")
    masks = [m.strip() for m in args.masks.split(",") if m.strip()]
    if not masks or len(set(masks)) != len(masks):
        raise ValueError(f"--masks needs one or more different inference masks, got {args.masks!r}")
    bad = [m for m in masks if m not in runs[0].config["inference_masks"]]
    if bad:
        raise ValueError(f"unknown --masks {bad}; the runs have {', '.join(runs[0].config['inference_masks'])}")
    top, random_n = (1, 1) if args.debug else (args.top, args.random)
    regions = {r.name: r.regions for r in runs}
    rows = select_rows(regions, gap, args.dataset, masks, top, random_n, args.seed)
    if not rows:
        raise ValueError("the rule selected no region")
    name = args.name or ("debug" if args.debug else "real_grid")
    paths = _paths(Path(args.out_dir), name)
    for p in paths.values():
        check_output_path(p)
    selection = {
        "command": "python -m src.experiments.inpainting.real_grid " + shlex.join(argv),
        "git_commit": _git_commit(),
        "config": _rel(Path(args.config)),
        "debug": bool(args.debug),
        "dataset": args.dataset, "masks": masks, "gap": list(gap), "top": top, "random": random_n, "seed": args.seed,
        "rule": rule_text(gap, args.dataset, masks, top, random_n, args.seed),
        "runs": [_run_record(r) for r in runs],
        "asymmetry": asymmetry(regions, gap, args.dataset, masks),
        "rows": [_row_record(r, runs) for r in rows],
    }
    paths["selection"].parent.mkdir(parents=True, exist_ok=True)
    paths["selection"].write_text(json.dumps(selection, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    paths["needed"].write_text("\n".join(needed_files(rp, runs, rows)) + "\n", encoding="utf-8")
    return paths


# --------------------------------------------------------------------------- build

def _row_key(rec: dict) -> tuple:
    return rec["dataset"], rec["book"], str(rec["page"]), str(rec["region_id"]), rec["inference_mask"]


def check_selection(sel: dict, rp: dict) -> list[RealRun]:
    """Reload the runs and refuse anything that changed since `select`."""
    runs = load_checked_runs([r["path"] for r in sel["runs"]], rp, frozen=not sel["debug"])
    for r, rec in zip(runs, sel["runs"]):
        now = _run_record(r)
        for k in ("name", "sha256", "page_list_sha256", "detector_cache_tag"):
            if now[k] != rec.get(k):
                raise ValueError(f"{r.name}: {k} is {now[k]!r} now but {rec.get(k)!r} at select time; rerun select")
    for rec in sel["rows"]:
        k = _row_key(rec)
        for r in runs:
            row = r.regions.get(k)
            if row is None:
                raise ValueError(f"{k}: no longer in {r.name}/per_region.csv; rerun select")
            if int(row["letters_in"]) != rec["letters_in"] or int(row["letters_out"]) != rec["letters_out"][r.name]:
                raise ValueError(f"{k}: counts in {r.name}/per_region.csv differ from the selection; rerun select")
    return runs


def page_regions(runs: list[RealRun], keys: list[tuple]) -> dict[tuple, dict[str, list[int]]]:
    """Every region box of each chosen (dataset, book, page, mask), from every run's regions.jsonl. All
    runs must agree (same input detection), and the count must equal per_page.csv's n_regions."""
    wanted = {k[:3] + (k[4],) for k in keys}
    pages: dict[tuple, dict[str, list[int]]] = {}
    for r in runs:
        found: dict[tuple, dict[str, list[int]]] = {pk: {} for pk in wanted}
        with open(r.path / "outputs" / "regions.jsonl", encoding="utf-8") as f:
            for line in f:
                j = json.loads(line)
                pk = (j["dataset"], j["book"], str(j["page"]), j["inference_mask"])
                if pk in wanted:
                    found[pk][str(j["region_id"])] = [int(v) for v in j["box"]]
        for pk, boxes in found.items():
            n = int(r.pages[pk]["n_regions"])
            if len(boxes) != n:
                raise ValueError(f"{pk}: {len(boxes)} regions in {r.name}/outputs/regions.jsonl, "
                                 f"per_page.csv says {n}")
            if pk in pages:
                ref = pages[pk]
                if set(boxes) != set(ref):
                    raise ValueError(f"{pk}: region ids differ between {r.name} and {runs[0].name}")
                for rid, box in boxes.items():
                    if box != ref[rid]:
                        raise ValueError(f"{pk}: region {rid} box {box} in {r.name} but {ref[rid]} in {runs[0].name}")
            pages[pk] = boxes
    for k in keys:
        if k[3] not in pages[k[:3] + (k[4],)]:
            raise ValueError(f"{k}: not in {runs[0].name}/outputs/regions.jsonl")
    return pages


def load_text_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    """The detector's refined text mask from a CachedDetector file, as uint8 0/255 (what page_hole wants)."""
    with np.load(path) as z:
        h, w = (int(v) for v in z["shape"])
        if (h, w) != tuple(shape):
            raise ValueError(f"{path}: cached mask is {h}x{w} but the input page is {shape[0]}x{shape[1]}")
        text = np.unpackbits(z["mask"], axis=1, count=w)[:h].astype(bool)
    return text.astype(np.uint8) * 255


def rebuild_hole(rp: dict, run: RealRun, key: tuple, boxes: dict[str, list[int]],
                 shape: tuple[int, int]) -> np.ndarray:
    """The run's inference hole for this page and mask, checked against its per_page and per_region hole_px."""
    mode = key[4]
    text = np.zeros((1, 1), np.uint8) if mode == "box" else load_text_mask(cache_file(rp, run, key), shape)
    hole = page_hole(mode, [TextRegion(bbox=tuple(b)) for b in boxes.values()], text, shape)
    got, want = int(hole.sum()), int(run.pages[key[:3] + (mode,)]["hole_px"])
    if got != want:
        raise ValueError(f"{key[:3] + (mode,)}: rebuilt hole has {got} px but {run.name}/per_page.csv says {want} "
                         f"(wrong detector cache file?)")
    x0, y0, x1, y1 = boxes[key[3]]
    got, want = int(hole[y0:y1, x0:x1].sum()), int(run.regions[key]["hole_px"])
    if got != want:
        raise ValueError(f"{key}: rebuilt hole has {got} px in the region but {run.name}/per_region.csv says {want}")
    return hole


def crop_for(box: list[int], shape: tuple[int, int], pad: int) -> tuple[int, int, int, int]:
    """qual_grid's square crop (as F1/F2) around a detector box (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    region = np.zeros(shape, bool)
    region[max(0, y0):y1, max(0, x0):x1] = True
    return square_crop(region, pad)


def _tile(img: np.ndarray, yyxx: tuple[int, int, int, int], size: int) -> np.ndarray:
    y0, y1, x0, x1 = yyxx
    return cv2.resize(np.ascontiguousarray(img[y0:y1, x0:x1]), (size, size), interpolation=_interp(y1 - y0, size))


def _scored_box(t: np.ndarray, box: list[int], yyxx: tuple[int, int, int, int], size: int) -> np.ndarray:
    """The scored region's box in blue, SCORED_GAP_PX outside the box on the resized tile, so it stays clear
    of the red hole ring (1 px outside the hole), which on box rows follows the box edge."""
    y0, y1, x0, x1 = yyxx
    s = size / (y1 - y0)
    g = SCORED_GAP_PX
    bx0, by0 = int(np.floor((box[0] - x0) * s)) - g, int(np.floor((box[1] - y0) * s)) - g
    bx1, by1 = int(np.ceil((box[2] - x0) * s)) + g - 1, int(np.ceil((box[3] - y0) * s)) + g - 1
    out = Image.fromarray(t)
    ImageDraw.Draw(out).rectangle([max(0, bx0), max(0, by0), min(size - 1, bx1), min(size - 1, by1)],
                                  outline=SCORED_RGB, width=1)
    return np.array(out)


def draw(rows: list[dict], tiles: list[list[np.ndarray]], labels: list[str], tile_px: int, title: str,
         footer: list[str]) -> Image.Image:
    font = ImageFont.truetype(str(font_path()), max(11, round(tile_px * 0.05)))
    line, margin, gap = int(font.size * 1.3), 8, 4
    strip_text = ["largest gap", "random"] + [mask_label(r["inference_mask"]) for r in rows]
    strip = int(max(font.getlength(s) for s in strip_text)) + 8
    n_cols = len(labels) + 1
    width = 2 * margin + strip + n_cols * (tile_px + gap)
    text_w = width - 2 * margin
    title_lines = _wrap(title, font, text_w) if title else []
    foot_lines = [ln for f in footer for ln in _wrap(f, font, text_w)]
    row_h = tile_px + line + 6
    height = 2 * margin + (len(title_lines) + 1) * line + 6 + len(rows) * row_h + len(foot_lines) * line + gap
    img = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(img)

    def col_x(c: int) -> int:
        return margin + strip + gap + c * (tile_px + gap)

    y = margin
    for ln in title_lines:
        d.text((margin, y), ln, font=font, fill=INK)
        y += line
    for c, h in enumerate(["input (hole in red)"] + labels):
        d.text((col_x(c), y + 2), _fit(h, font, tile_px), font=font, fill=INK)
    y += line + 6
    for rec, row_tiles in zip(rows, tiles):
        mid = y + tile_px // 2
        d.text((margin, mid - line), mask_label(rec["inference_mask"]), font=font, fill=INK)
        d.text((margin, mid), "largest gap" if rec["reason"] == "gap" else "random", font=font, fill=INK)
        under = [f"{rec['book']} p{rec['page']} r{rec['region_id']}"]
        under += [f"{rec['letters_out'][name]} / {rec['letters_in']} letters left" for name in rec["_runs"]]
        for c, (t, txt) in enumerate(zip(row_tiles, under)):
            img.paste(Image.fromarray(t), (col_x(c), y))
            d.text((col_x(c), y + tile_px + 3), _fit(txt, font, tile_px), font=font, fill=INK)
        y += row_h
    y += gap
    for ln in foot_lines:
        d.text((margin, y), ln, font=font, fill=INK)
        y += line
    return img


def cmd_build(args: argparse.Namespace, argv: list[str]) -> dict[str, Path]:
    if args.tile < MIN_TILE:
        raise ValueError(f"--tile must be >= {MIN_TILE} px, got {args.tile}")
    if args.pad < 0:
        raise ValueError(f"--pad must be >= 0, got {args.pad}")
    name = args.name or ("debug" if args.debug else "real_grid")
    paths = _paths(Path(args.out_dir), name)
    for k in ("png", "sidecar"):
        check_output_path(paths[k])
    if not paths["selection"].is_file():
        raise FileNotFoundError(f"{paths['selection']} not found: run `select --name {name}` first")
    sel = json.loads(paths["selection"].read_text(encoding="utf-8"))
    rp = load_config(sel["config"])
    runs = check_selection(sel, rp)
    keys = [_row_key(r) for r in sel["rows"]]
    rows_obj = [Row(r["reason"], k) for r, k in zip(sel["rows"], keys)]
    needed = needed_files(rp, runs, rows_obj)
    listed = paths["needed"].read_text(encoding="utf-8").splitlines() if paths["needed"].is_file() else None
    if listed != needed:
        raise ValueError(f"{paths['needed']} doesn't match the selection; rerun select")
    missing = [p for p in needed if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} needed files missing (copy them from Explorer with "
                                f"rsync -rtk --files-from={_rel(paths['needed'])}; -k because Explorer's data/ "
                                f"is a symlink):\n  " + "\n  ".join(missing))
    regs = page_regions(runs, keys)
    refs = {(p.dataset, p.book, str(p.index)): p
            for p in resolve(rp, [{"dataset": k[0], "book": k[1], "page": int(k[2])} for k in keys])}

    labels = [x.strip() for x in args.labels.split(",")] if args.labels else [RUN_LABELS.get(r.name, r.name) for r in runs]
    if len(labels) != len(runs):
        raise ValueError(f"--labels gives {len(labels)} names for {len(runs)} runs")
    masks = sel["masks"]
    order = display_order(rows_obj, masks)
    by_key = {k: r for k, r in zip(keys, sel["rows"])}
    recs, tiles = [], []
    for row in order:
        rec = dict(by_key[row.key])
        inp = bc.load_image(refs[row.page].image_path)
        boxes = regs[row.page + (row.mask,)]
        box = boxes[row.key[3]]
        hole = rebuild_hole(rp, runs[0], row.key, boxes, inp.shape[:2])
        yyxx = crop_for(box, inp.shape[:2], args.pad)
        row_tiles = [_scored_box(outlined(inp, hole, yyxx, args.tile), box, yyxx, args.tile)]
        for r in runs:
            out = bc.load_image(str(output_png(r, row.key)))
            if out.shape != inp.shape:
                raise ValueError(f"{output_png(r, row.key)}: shape {out.shape} but the input page is {inp.shape}")
            row_tiles.append(_tile(out, yyxx, args.tile))
        rec["_runs"] = [r.name for r in runs]
        recs.append(rec)
        tiles.append(row_tiles)
        by_key[row.key]["crop_yyxx"] = list(yyxx)
    footer = [OUTLINE_NOTE, f"Selection: {sel['rule']}."]
    title = args.title or ""
    img = draw(recs, tiles, labels, args.tile, title, footer)

    sidecar = {
        "command": "python -m src.experiments.inpainting.real_grid " + shlex.join(argv),
        "select_command": sel["command"],
        "git_commit": _git_commit(),
        "selection": sel["rule"], "seed": sel["seed"], "gap": sel["gap"], "masks": masks, "debug": sel["debug"],
        "tile_px": args.tile, "pad_px": args.pad,
        "runs": [{**rec, "label": lab} for rec, lab in zip(sel["runs"], labels)],
        "asymmetry": sel["asymmetry"],
        "rows": [by_key[row.key] for row in order],
        "titles": sorted({k[1] for k in keys}),
        "credit": CREDITS[sel["dataset"]],
        "note": OUTLINE_NOTE + " Counts are per_region.csv letters_out / letters_in; no OCR text is stored.",
    }
    paths["png"].parent.mkdir(parents=True, exist_ok=True)
    img.save(paths["png"])
    paths["sidecar"].write_text(json.dumps(sidecar, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return paths


# --------------------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("select", "build"):
        p = sub.add_parser(name)
        p.add_argument("--name", default=None, help="file stem under --out-dir (default real_grid; debug with --debug)")
        p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="must be gitignored")
        p.add_argument("--debug", action="store_true",
                       help="select: 1 gap + 1 random row per mask, frozen page list not required; name 'debug'")
    s = sub.choices["select"]
    s.add_argument("--config", default=DEFAULT_CONFIG,
                   help="real-page config (page list, dataset roots); build reuses the one recorded here")
    s.add_argument("--runs", nargs="+", default=list(DEFAULT_RUNS), help="real_pages run folders, one column each")
    s.add_argument("--gap", default=",".join(DEFAULT_GAP), help="A,B: rank by letters_out(A) - letters_out(B)")
    s.add_argument("--dataset", default="openmantra", choices=DATASETS)
    s.add_argument("--masks", default=",".join(DEFAULT_MASKS), help="comma-separated inference masks")
    s.add_argument("--top", type=int, default=2, help="largest-gap regions per mask")
    s.add_argument("--random", type=int, default=1, help="seeded random regions per mask")
    s.add_argument("--seed", type=int, default=0)
    b = sub.choices["build"]
    b.add_argument("--tile", type=int, default=256, help="tile size in px")
    b.add_argument("--pad", type=int, default=32, help="px around the box before squaring")
    b.add_argument("--labels", default=None, help="comma-separated column names, one per run")
    b.add_argument("--title", default=None, help="optional title line")
    return ap


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    if args.cmd == "select":
        paths = cmd_select(args, argv)
        sel = json.loads(paths["selection"].read_text(encoding="utf-8"))
        print(f"{len(sel['rows'])} rows ({sel['rule']})")
        for r in sel["rows"]:
            outs = " / ".join(str(v) for v in r["letters_out"].values())
            print(f"  {r['reason']:6s} {r['inference_mask']:10s} {r['book']} p{r['page']} r{r['region_id']}: "
                  f"letters left {outs} of {r['letters_in']}")
        n = len(paths["needed"].read_text(encoding="utf-8").splitlines())
        print(f"-> {paths['selection']}\n-> {paths['needed']} ({n} files for build)")
    else:
        paths = cmd_build(args, argv)
        print(f"-> {paths['png']}  (+ {paths['sidecar'].name})")


if __name__ == "__main__":
    main()
