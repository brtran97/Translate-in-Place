"""Qualitative grids of saved run_eval outputs (Experiment 1).

For chosen synthetic samples, one row per inference mask:
    mask | input (hole outlined) | target | each run's output, with that sample's scores under each tile.
Nothing is rerun: pixels come from <run>/outputs/<mask>/<sample_id>.png and scores from
<run>/per_sample.csv. The crops derive from Manga109, so the figure may only be written to a
gitignored path (checked with git check-ignore; default results/debug/qual_grid/). Any figure used in
the report credits the author ("courtesy of [Author]") and cites Manga109; the JSON sidecar lists the
titles shown.

Keys name one score as RUN:MASK:METRIC (RUN is the run folder's name), or a paired gap as
KEY-KEY (both sides the same metric; inf - inf counts as 0). "worst" follows the metric's direction:
higher LPIPS/MAE/MSE, lower PSNR/SSIM; for a gap A-B, worst means A furthest behind B.

Selection, in order:
    filters    --ids A,B   --background TYPE[,TYPE]   --where 'KEY<v' (repeatable; <, >, <=, >=)
    order      --sort KEY [--order worst|best]     (default: given --ids order, else sample id)
    count      one of --top N (needs --sort) | --random N | --per-background N
               default: everything that matches if --ids or --sort is given, otherwise --random 8

Usage:
    python -m src.experiments.inpainting.qual_grid --name c2_bubble_marks --background white_bubble \\
        --masks box --sort community_lama:box:lpips-big_lama:box:lpips --top 12
    python -m src.experiments.inpainting.qual_grid --name dark_fill_ssim_psnr --background dark_fill \\
        --masks box --metrics ssim,psnr --where 'community_lama:box:ssim-big_lama:box:ssim<0' \\
        --sort community_lama:box:psnr-big_lama:box:psnr --order best --top 6
    python -m src.experiments.inpainting.qual_grid --debug
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import operator
import os
import random
import re
import shlex
import subprocess
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from src.data.synth.io import BACKGROUNDS, load_sample
from src.eval.bootstrap import LOWER_IS_BETTER
from src.eval.image_metrics import check_outside, eval_region
from src.experiments.inpainting.run_eval import _git_commit, inference_mask
from src.pipeline.masks import dilate

METRICS = tuple(LOWER_IS_BETTER)  # mae, mse, psnr, ssim, lpips
METRIC_NAMES = {"mae": "MAE", "mse": "MSE", "psnr": "PSNR", "ssim": "SSIM", "lpips": "LPIPS"}
METRIC_DIGITS = {"mae": 2, "mse": 1, "psnr": 2, "ssim": 3, "lpips": 3}
DEFAULT_RUNS = tuple(f"results/inpainting/{n}" for n in ("white_fill", "telea", "big_lama", "community_lama"))
RUN_LABELS = {"white_fill": "white fill", "telea": "C0 Telea", "big_lama": "C1 big-lama",
              "community_lama": "C2 community LaMa", "c3": "C3 LaMa, random masks", "c4": "C4 LaMa, text masks"}
DEFAULT_OUT_DIR = Path("results/debug/qual_grid")
DEFAULT_RANDOM = 8
DEBUG_SAMPLES = 3
MIN_TILE = 32
MAX_HEIGHT = 60_000
CREDIT_NOTE = ("Manga109 pixels: credit each title's author in the caption (\"courtesy of [Author]\") and cite "
               "Manga109. Manga109 does not include author names; look them up per title.")

_M = "|".join(METRICS)
_KEY_RE = re.compile(rf"^([^:]+):([^:]+):({_M})$")
_GAP_RE = re.compile(rf"^([^:]+:[^:]+:(?:{_M}))-([^:]+:[^:]+:(?:{_M}))$")
_WHERE_RE = re.compile(r"^(.+?)(<=|>=|<|>)(.+)$")
_OPS = {"<": operator.lt, ">": operator.gt, "<=": operator.le, ">=": operator.ge}
_ROW_SAME = ("background", "book", "page", "eval_px", "hole_px")  # must agree across runs

BG = (225, 225, 225)
INK = (0, 0, 0)
HOLE_RGB = (230, 0, 0)


# --------------------------------------------------------------------------- runs


@dataclass
class Run:
    name: str
    path: Path
    config: dict
    summary: dict
    rows: dict[tuple[str, str], dict]  # (sample_id, inference_mask) -> parsed row

    @property
    def record(self) -> dict:
        return self.config.get("inpainter_record") or self.summary.get("inpainter") or {}

    @property
    def caveat(self) -> str | None:
        return self.record.get("caveat")


def _parse_row(r: dict, where: str) -> dict:
    sid, mask = r["sample_id"], r["inference_mask"]
    row = {"sample_id": sid, "inference_mask": mask, "background": r["background"], "book": r["book"],
           "page": r["page"], "eval_px": int(r["eval_px"]), "hole_px": int(r["hole_px"])}
    for m in METRICS:
        v = r.get(m, "")
        if v == "":
            if m == "psnr" and r.get("mse", "") != "" and float(r["mse"]) == 0:
                row[m] = math.inf  # run_eval leaves PSNR blank for an exact fill
                continue
            raise ValueError(f"{where}: {sid} [{mask}] has no {m}")
        row[m] = float(v)
    return row


def load_run(path: str | Path) -> Run:
    p = Path(path)
    for f in ("config.yaml", "per_sample.csv", "summary.json"):
        if not (p / f).is_file():
            extra = " (an incomplete run: run_eval writes summary.json last)" if f == "summary.json" else ""
            raise FileNotFoundError(f"{p}: no {f}{extra}")
    config = yaml.safe_load((p / "config.yaml").read_text(encoding="utf-8")) or {}
    summary = json.loads((p / "summary.json").read_text(encoding="utf-8"))
    rows: dict[tuple[str, str], dict] = {}
    with open(p / "per_sample.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            row = _parse_row(r, str(p / "per_sample.csv"))
            k = (row["sample_id"], row["inference_mask"])
            if k in rows:
                raise ValueError(f"{p}: {k} appears twice in per_sample.csv")
            rows[k] = row
    if not rows:
        raise ValueError(f"{p}: per_sample.csv has no rows")
    sids = {sid for sid, _ in rows}
    masks = {m for _, m in rows}
    gap = sorted({(sid, m) for sid in sids for m in masks} - set(rows))
    if gap:
        raise ValueError(f"{p}: per_sample.csv doesn't cover every sample x inference mask "
                         f"({len(gap)} missing, e.g. {gap[:2]})")
    return Run(p.name, p, config, summary, rows)


def load_runs(paths: list[str | Path]) -> list[Run]:
    """Load runs and check that their per-sample rows describe the same samples and holes."""
    runs = [load_run(p) for p in paths]
    names = [r.name for r in runs]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"run names must be unique (a key names a run by its folder): {', '.join(dup)}")
    for r in runs:
        if ":" in r.name:
            raise ValueError(f"run folder name {r.name!r} contains ':', which keys use as a separator")
    first = runs[0]
    for r in runs[1:]:
        a, b = set(first.rows), set(r.rows)
        if a != b:
            only_a, only_b = sorted(a - b), sorted(b - a)
            raise ValueError(f"{first.name} and {r.name} cover different (sample, mask) rows: "
                             f"{len(only_a)} only in {first.name} (e.g. {only_a[:2]}), "
                             f"{len(only_b)} only in {r.name} (e.g. {only_b[:2]})")
        for k, row in r.rows.items():
            for f in _ROW_SAME:
                if row[f] != first.rows[k][f]:
                    raise ValueError(f"{k}: {f} is {first.rows[k][f]!r} in {first.name} but {row[f]!r} in {r.name}")
    return runs


def resolve_data_root(runs: list[Run], override: str | Path | None) -> Path:
    if override is not None:
        return Path(override)
    raw = [(r.config.get("data") or {}).get("root") for r in runs]
    if None in raw:
        raise ValueError("a run's config.yaml has no data.root; pass --data-root")
    roots = {Path(x) for x in raw}  # Path() so 'data/x' and './data/x/' agree
    if len(roots) != 1:
        raise ValueError(f"runs disagree on data.root ({sorted(map(str, roots))}); pass --data-root")
    return roots.pop()


def resolve_eval_dilate(runs: list[Run]) -> int:
    vals = {int((r.config.get("metrics") or {}).get("eval_dilate_px", 5)) for r in runs}
    if len(vals) != 1:
        raise ValueError(f"runs use different metrics.eval_dilate_px: {sorted(vals)}")
    return vals.pop()


def available_masks(runs: list[Run]) -> list[str]:
    present = {m for _, m in runs[0].rows}
    order = [m for m in (runs[0].config.get("inference_masks") or []) if m in present]
    return order + sorted(present - set(order))


def sample_info(runs: list[Run]) -> dict[str, dict]:
    """sample_id -> background/book/page/eval_px, in sample-id order."""
    info: dict[str, dict] = {}
    for (sid, _), row in sorted(runs[0].rows.items()):
        info.setdefault(sid, {k: row[k] for k in ("background", "book", "page", "eval_px")})
    return info


# --------------------------------------------------------------------------- keys


@dataclass(frozen=True)
class Score:
    run: str
    mask: str
    metric: str

    def text(self) -> str:
        return f"{self.run}:{self.mask}:{self.metric}"


@dataclass(frozen=True)
class Key:
    """One score, or the paired gap a - b of the same metric."""
    a: Score
    b: Score | None = None

    @property
    def metric(self) -> str:
        return self.a.metric

    def text(self) -> str:
        return self.a.text() if self.b is None else f"{self.a.text()}-{self.b.text()}"

    def value(self, runs: dict[str, Run], sid: str) -> float:
        va = runs[self.a.run].rows[(sid, self.a.mask)][self.a.metric]
        if self.b is None:
            return va
        vb = runs[self.b.run].rows[(sid, self.b.mask)][self.b.metric]
        return 0.0 if va == vb else va - vb  # inf - inf counts as no gap


def _score(text: str, runs: dict[str, Run], masks: set[str]) -> Score:
    m = _KEY_RE.match(text.strip())
    if not m:
        raise ValueError(f"bad key {text!r}: expected RUN:MASK:METRIC with METRIC one of {', '.join(METRICS)}")
    run, mask, metric = m.groups()
    if run not in runs:
        raise ValueError(f"key {text!r}: unknown run {run!r} (runs: {', '.join(runs)})")
    if mask not in masks:
        raise ValueError(f"key {text!r}: unknown inference mask {mask!r} (masks: {', '.join(sorted(masks))})")
    return Score(run, mask, metric)


def parse_key(text: str, runs: dict[str, Run], masks: set[str]) -> Key:
    text = text.strip()
    gap = _GAP_RE.match(text)
    if gap:
        a, b = (_score(t, runs, masks) for t in gap.groups())
        if a.metric != b.metric:
            raise ValueError(f"gap {text!r} subtracts {b.metric} from {a.metric}; both sides must name the same metric")
        return Key(a, b)
    return Key(_score(text, runs, masks))


def parse_where(text: str, runs: dict[str, Run], masks: set[str]) -> tuple[Key, str, float]:
    """'KEY<v' etc. The operator is found first, so a negative threshold ('KEY<-0.05') works."""
    m = _WHERE_RE.match(text.strip())
    if not m:
        raise ValueError(f"bad --where {text!r}: expected KEY<v, KEY>v, KEY<=v or KEY>=v")
    key_text, op, val = m.groups()
    try:
        v = float(val)
    except ValueError:
        raise ValueError(f"bad --where {text!r}: {val!r} is not a number") from None
    return parse_key(key_text, runs, masks), op, v


# --------------------------------------------------------------------------- selection


@dataclass
class Selection:
    ids: list[str]
    rule: str


def select(info: dict[str, dict], runs: dict[str, Run], *, ids: list[str] | None = None,
           backgrounds: list[str] | None = None, where: list[tuple[Key, str, float]] = (),
           sort: Key | None = None, order: str | None = None, top: int | None = None,
           random_n: int | None = None, per_background: int | None = None, seed: int = 0) -> Selection:
    counts = [n for n in (top, random_n, per_background) if n is not None]
    if len(counts) > 1:
        raise ValueError("give at most one of --top, --random, --per-background")
    if any(n < 1 for n in counts):
        raise ValueError("--top / --random / --per-background need N >= 1")
    if top is not None and sort is None:
        raise ValueError("--top needs --sort (use --random N for an unsorted subset)")
    if order is not None and sort is None:
        raise ValueError("--order needs --sort")
    if order not in (None, "worst", "best"):
        raise ValueError(f"--order must be worst or best, got {order!r}")
    order = order or "worst"

    rule: list[str] = []
    if ids:
        unknown = [i for i in ids if i not in info]
        if unknown:
            raise ValueError(f"unknown sample ids: {', '.join(unknown)}")
        cands = list(dict.fromkeys(ids))
        rule.append(f"samples {', '.join(cands)}")
    else:
        cands = list(info)

    def narrow(keep, stage: str) -> None:
        nonlocal cands
        before = len(cands)
        cands = [s for s in cands if keep(s)]
        if not cands:
            raise ValueError(f"no samples left after {stage} ({before} before it)")
        rule.append(stage)

    if backgrounds:
        bad = [b for b in backgrounds if b not in BACKGROUNDS]
        if bad:
            raise ValueError(f"unknown background type(s) {bad}; types: {', '.join(BACKGROUNDS)}")
        narrow(lambda s: info[s]["background"] in backgrounds, f"background {' or '.join(backgrounds)}")
    for key, op, v in where:
        narrow(lambda s, key=key, op=op, v=v: _OPS[op](key.value(runs, s), v), f"{key.text()} {op} {v:g}")

    if sort is not None:
        descending = LOWER_IS_BETTER[sort.metric] == (order == "worst")
        cands.sort(key=lambda s: (-sort.value(runs, s) if descending else sort.value(runs, s), s))
        rule.append(f"sorted {order} first by {sort.text()}")
    pos = {s: i for i, s in enumerate(cands)}

    def pick(group: list[str], n: int, rng: random.Random) -> list[str]:
        chosen = rng.sample(sorted(group), min(n, len(group)))  # sample from id order: stable under --sort
        return sorted(chosen, key=pos.__getitem__)

    if top is not None:
        cands = cands[:top]
        rule.append(f"first {top}")
    elif per_background is not None:
        rng = random.Random(seed)
        out: list[str] = []
        for bg in BACKGROUNDS:
            group = [s for s in cands if info[s]["background"] == bg]
            out += group[:per_background] if sort is not None else pick(group, per_background, rng)
        cands = out
        rule.append(f"{'first' if sort is not None else f'random (seed {seed})'} {per_background} per background type")
    elif random_n is not None or not (ids or sort is not None):
        n = random_n if random_n is not None else DEFAULT_RANDOM
        cands = pick(cands, n, random.Random(seed))
        rule.append(f"random {n} (seed {seed})")
    return Selection(cands, "; ".join(rule))


# --------------------------------------------------------------------------- tiles


def square_crop(region: np.ndarray, pad: int) -> tuple[int, int, int, int]:
    """(y0, y1, x0, x1): a square around the region's bounding box plus `pad`, as large as the
    longer side, centred on the region and shifted to stay inside the image."""
    ys, xs = np.nonzero(region)
    if ys.size == 0:
        raise ValueError("empty evaluation region")
    H, W = region.shape
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    side = min(max(y1 - y0, x1 - x0) + 2 * pad, H, W)

    def start(lo: int, hi: int, n: int) -> int:
        s = int(round((lo + hi) / 2 - side / 2))
        return min(max(s, 0), n - side)

    sy, sx = start(y0, y1, H), start(x0, x1, W)
    return sy, sy + side, sx, sx + side


def crop_box(region: np.ndarray, crop: str, pad: int) -> tuple[int, int, int, int]:
    H, W = region.shape
    if crop == "full":
        if H != W:
            raise ValueError(f"--crop full needs square crops, got {H}x{W}")
        return 0, H, 0, W
    if crop == "text":
        return square_crop(region, pad)
    raise ValueError(f"--crop must be text or full, got {crop!r}")


def _interp(side: int, size: int) -> int:
    return cv2.INTER_AREA if side > size else cv2.INTER_NEAREST  # never smooth screentone when enlarging


def tile(img: np.ndarray, box: tuple[int, int, int, int], size: int) -> np.ndarray:
    y0, y1, x0, x1 = box
    return cv2.resize(np.ascontiguousarray(img[y0:y1, x0:x1]), (size, size), interpolation=_interp(y1 - y0, size))


def outlined(img: np.ndarray, hole: np.ndarray, box: tuple[int, int, int, int], size: int) -> np.ndarray:
    """The input tile with a 1 px red contour just outside the hole, drawn after the resize."""
    t = tile(img, box, size).copy()
    y0, y1, x0, x1 = box
    m = cv2.resize(hole[y0:y1, x0:x1].astype(np.uint8) * 255, (size, size), interpolation=_interp(y1 - y0, size)) > 0
    ring = (dilate(m.astype(np.uint8) * 255, 1) > 0) & ~m
    t[ring] = HOLE_RGB
    return t


def fmt_value(metric: str, v: float) -> str:
    if math.isinf(v):
        return "∞" if v > 0 else "−∞"
    return f"{v:.{METRIC_DIGITS[metric]}f}".replace("-", "−")


def _score_entries(row: dict, metrics: list[str]) -> list[str]:
    return [f"{METRIC_NAMES[m]} {fmt_value(m, row[m])}" for m in metrics]


def score_lines(row: dict, metrics: list[str], font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    """The scores for one tile, wrapped between metrics (never inside one) to fit `width`."""
    lines: list[str] = []
    for e in _score_entries(row, metrics):
        trial = f"{lines[-1]}  {e}" if lines else e
        if lines and font.getlength(trial) <= width:
            lines[-1] = trial
        else:
            lines.append(e)
    return [_fit(ln, font, width) for ln in lines]


def first_sentence(text: str) -> str:
    text = " ".join(text.split())
    return re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0]


# --------------------------------------------------------------------------- drawing


def font_path() -> Path:
    import matplotlib
    p = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    if not p.is_file():
        raise FileNotFoundError(f"DejaVu Sans not found at {p} (it ships with matplotlib)")
    return p


def _wrap(text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    lines: list[str] = []
    cur = ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if cur and font.getlength(trial) > width:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    return lines + ([cur] if cur else [])


def _fit(text: str, font: ImageFont.FreeTypeFont, width: int) -> str:
    if font.getlength(text) <= width:
        return text
    while text and font.getlength(text + "…") > width:
        text = text[:-1]
    return text + "…"


@dataclass
class Geometry:
    tile: int
    n_cols: int  # input, target, runs
    strip: int
    line: int
    score_lines: int = 1
    margin: int = 8
    gap: int = 4

    @property
    def width(self) -> int:
        return 2 * self.margin + self.strip + self.n_cols * (self.tile + self.gap)

    @property
    def text_width(self) -> int:
        return self.width - 2 * self.margin

    def col_x(self, c: int) -> int:
        return self.margin + self.strip + self.gap + c * (self.tile + self.gap)

    @property
    def label_h(self) -> int:
        return self.line + 6

    @property
    def row_h(self) -> int:
        return self.tile + self.score_lines * self.line + 6


def layout(tile_px: int, n_runs: int, masks: list[str], font: ImageFont.FreeTypeFont,
           n_score_lines: int = 1) -> Geometry:
    line = int(font.size * 1.3)
    strip = int(max(font.getlength(m) for m in masks)) + 8
    return Geometry(tile_px, 2 + n_runs, strip, line, n_score_lines)


def figure_height(g: Geometry, n_samples: int, n_masks: int, title_lines: int, footer_lines: int) -> int:
    head = title_lines * g.line + g.label_h  # title, column headers
    body = n_samples * (g.label_h + n_masks * g.row_h)
    foot = footer_lines * g.line + (g.gap if footer_lines else 0)
    return 2 * g.margin + head + body + foot


# --------------------------------------------------------------------------- output guard


def check_output_path(path: str | Path) -> bool:
    """Allow writing `path` only if git would ignore it. True: inside a repo and ignored.
    False: outside any git work tree (allowed, with a warning). Raises otherwise (fail closed)."""
    p = Path(path).resolve()
    parent = p.parent
    while not parent.exists():
        parent = parent.parent
    env = {**os.environ, "LC_ALL": "C"}  # English messages, so "not a git repository" matches
    top = subprocess.run(["git", "-C", str(parent), "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                         env=env)
    if top.returncode != 0:
        if "not a git repository" in top.stderr:
            warnings.warn(f"{p} is outside any git repository; writing it, but keep licensed figures out of git")
            return False
        raise RuntimeError(f"git rev-parse failed for {parent} (exit {top.returncode}): {top.stderr.strip()}")
    toplevel = Path(top.stdout.strip()).resolve()
    rel = p.relative_to(toplevel)
    chk = subprocess.run(["git", "-C", str(toplevel), "check-ignore", "-q", "--", str(rel)],
                         capture_output=True, text=True, env=env)
    if chk.returncode == 0:
        return True
    if chk.returncode == 1:
        raise PermissionError(f"{p} is not gitignored: refusing to write a figure with Manga109 pixels there "
                              f"(use the default {DEFAULT_OUT_DIR}/ or another ignored folder)")
    raise RuntimeError(f"git check-ignore failed for {rel} (exit {chk.returncode}): {chk.stderr.strip()}")


# --------------------------------------------------------------------------- grid


@dataclass
class Grid:
    image: Image.Image
    samples: list[dict]


def build_grid(runs: list[Run], data_root: Path, ids: list[str], masks: list[str], metrics: list[str], *,
               crop: str = "text", pad: int = 32, tile_px: int = 256, labels: list[str] | None = None,
               eval_dilate_px: int = 5, title: str = "", font_size: int | None = None) -> Grid:
    """Check every selected tile, then draw the grid."""
    if pad < 0:
        raise ValueError(f"--pad must be >= 0, got {pad} (a negative pad would crop the text out)")
    if tile_px < MIN_TILE:
        raise ValueError(f"--tile must be >= {MIN_TILE} px, got {tile_px}")
    info = sample_info(runs)
    labels = labels or [RUN_LABELS.get(r.name, r.name) for r in runs]
    if len(labels) != len(runs):
        raise ValueError(f"--labels gives {len(labels)} names for {len(runs)} runs")
    markers, footer = {}, []
    for r, lab in zip(runs, labels):
        if r.caveat:
            markers[r.name] = "*" * (len(footer) + 1)
            footer.append(f"{markers[r.name]} {lab}: {first_sentence(r.caveat)}")

    font = ImageFont.truetype(str(font_path()), font_size or max(11, round(tile_px * 0.05)))
    texts_for = {}
    for sid in ids:
        for mask in masks:
            for r in runs:
                if (sid, mask) not in r.rows:
                    raise ValueError(f"{sid}: no {mask!r} row in {r.name}")
                texts_for[(sid, mask, r.name)] = score_lines(r.rows[(sid, mask)], metrics, font, tile_px)
    n_score_lines = max((len(v) for v in texts_for.values()), default=1)
    g = layout(tile_px, len(runs), masks, font, n_score_lines)
    title_lines = _wrap(title, font, g.text_width) if title else []
    footer_lines = [ln for f in footer for ln in _wrap(f, font, g.text_width)]
    height = figure_height(g, len(ids), len(masks), len(title_lines), len(footer_lines))
    if height > MAX_HEIGHT:
        raise ValueError(f"the figure would be {height} px tall (limit {MAX_HEIGHT}); choose fewer samples "
                         f"(--top / --random) or fewer --masks")

    # Pass 1: load and check everything; keep only the small tiles.
    blocks, records = [], []
    for sid in ids:
        meta = info[sid]
        s = load_sample(data_root / sid)
        if s.background != meta["background"]:
            raise ValueError(f"{sid}: background {s.background!r} in {data_root} but {meta['background']!r} in the runs")
        region = eval_region(s.mask_pixel, s.mask_box, eval_dilate_px)
        box = crop_box(region, crop, pad)
        rows, scores = [], {}
        for mask in masks:
            row0 = runs[0].rows.get((sid, mask))
            if row0 is None:
                raise ValueError(f"{sid}: no {mask!r} row in the runs")
            if int(region.sum()) != row0["eval_px"]:
                raise ValueError(f"{sid}: evaluation region has {int(region.sum())} px here but eval_px "
                                 f"{row0['eval_px']} in the runs (wrong --data-root?)")
            hole = inference_mask(s, mask)
            if int(hole.sum()) != row0["hole_px"]:
                raise ValueError(f"{sid} [{mask}]: hole has {int(hole.sum())} px here but hole_px "
                                 f"{row0['hole_px']} in the runs (wrong --data-root?)")
            tiles = [outlined(s.input, hole, box, tile_px), tile(s.target, box, tile_px)]
            texts: list[list[str]] = [[], []]
            for r in runs:
                p = r.path / "outputs" / mask / f"{sid}.png"
                if not p.is_file():
                    raise FileNotFoundError(f"{p} is missing (was {r.name} run with save_outputs: true?)")
                with Image.open(p) as im:
                    out = np.array(im.convert("RGB"))
                check_outside(out, s.input, hole, 0, what=f"{r.name} [{mask}] {sid}: saved output and input")
                tiles.append(tile(out, box, tile_px))
                rr = r.rows[(sid, mask)]
                texts.append(texts_for[(sid, mask, r.name)])
                scores.setdefault(r.name, {})[mask] = {m: (None if math.isinf(rr[m]) else rr[m]) for m in METRICS}
            rows.append((mask, tiles, texts))
        blocks.append((sid, meta, rows))
        records.append({"sample_id": sid, "background": meta["background"], "book": meta["book"],
                        "page": meta["page"], "crop_yyxx": list(box), "scores": scores})

    # Pass 2: draw.
    img = Image.new("RGB", (g.width, height), BG)
    d = ImageDraw.Draw(img)
    y = g.margin
    for ln in title_lines:
        d.text((g.margin, y), ln, font=font, fill=INK)
        y += g.line
    heads = ["input (hole outlined)", "target"] + [lab + markers.get(r.name, "") for r, lab in zip(runs, labels)]
    for c, h in enumerate(heads):
        d.text((g.col_x(c), y + 2), _fit(h, font, g.tile), font=font, fill=INK)
    y += g.label_h
    for sid, meta, rows in blocks:
        where = f"   {meta['book']} p. {meta['page']}" if meta["book"] else ""
        d.text((g.margin, y + 3), _fit(f"{sid}   {meta['background']}{where}", font, g.text_width),
               font=font, fill=INK)
        y += g.label_h
        for mask, tiles, texts in rows:
            d.text((g.margin, y + g.tile // 2 - g.line // 2), mask, font=font, fill=INK)
            for c, (t, txt) in enumerate(zip(tiles, texts)):
                img.paste(Image.fromarray(t), (g.col_x(c), y))
                for i, ln in enumerate(txt):
                    d.text((g.col_x(c), y + g.tile + 3 + i * g.line), ln, font=font, fill=INK)
            y += g.row_h
    if footer_lines:
        y += g.gap
        for ln in footer_lines:
            d.text((g.margin, y), ln, font=font, fill=INK)
            y += g.line
    return Grid(img, records)


# --------------------------------------------------------------------------- CLI


def _csv_list(s: str | None) -> list[str] | None:
    return [x.strip() for x in s.split(",") if x.strip()] if s else None


def run(args: argparse.Namespace, argv: list[str]) -> tuple[Path, Path, Selection]:
    runs = load_runs(args.runs)
    by_name = {r.name: r for r in runs}
    data_root = resolve_data_root(runs, args.data_root)
    eval_px = resolve_eval_dilate(runs)
    avail = available_masks(runs)
    masks = _csv_list(args.masks) or avail
    bad = [m for m in masks if m not in avail]
    if bad:
        raise ValueError(f"unknown --masks {bad}; the runs have {', '.join(avail)}")
    metrics = _csv_list(args.metrics) or ["lpips", "mae"]
    bad = [m for m in metrics if m not in METRICS]
    if bad:
        raise ValueError(f"unknown --metrics {bad}; choose from {', '.join(METRICS)}")
    maskset = set(avail)
    where = [parse_where(w, by_name, maskset) for w in (args.where or [])]
    sort = parse_key(args.sort, by_name, maskset) if args.sort else None
    info = sample_info(runs)
    random_n = args.random
    if args.debug and not (args.ids or sort or args.top or args.per_background or random_n):
        random_n = DEBUG_SAMPLES
    sel = select(info, by_name, ids=_csv_list(args.ids), backgrounds=_csv_list(args.background), where=where,
                 sort=sort, order=args.order, top=args.top, random_n=random_n,
                 per_background=args.per_background, seed=args.seed)
    if args.debug and len(sel.ids) > DEBUG_SAMPLES:
        sel = Selection(sel.ids[:DEBUG_SAMPLES], sel.rule + f"; debug: first {DEBUG_SAMPLES}")

    name = "debug" if args.debug and not args.name else (args.name or "grid")
    out = Path(args.out) if args.out else DEFAULT_OUT_DIR / f"{name}.png"
    if out.suffix.lower() != ".png":
        raise ValueError(f"--out must end in .png, got {out}")
    side = out.with_suffix(".json")
    for p in (out, side):  # both checked before anything is written
        check_output_path(p)

    labels = _csv_list(args.labels)
    title = args.title if args.title is not None else f"{', '.join(masks)} mask(s): {sel.rule}"
    grid = build_grid(runs, data_root, sel.ids, masks, metrics, crop="text" if args.debug else args.crop,
                      pad=args.pad, tile_px=args.tile, labels=labels, eval_dilate_px=eval_px, title=title)
    labels = labels or [RUN_LABELS.get(r.name, r.name) for r in runs]
    sidecar = {
        "command": "python -m src.experiments.inpainting.qual_grid " + shlex.join(argv),
        "argv": argv,
        "git_commit": _git_commit(),
        "data_root": str(data_root.resolve()),
        "eval_dilate_px": eval_px,
        "selection": sel.rule,
        "masks": masks,
        "metrics_shown": metrics,
        "crop": "text" if args.debug else args.crop, "pad_px": args.pad, "tile_px": args.tile,
        "runs": [{"name": r.name, "label": lab, "path": str(r.path), "inpainter": r.record.get("name"),
                  "sha256": r.record.get("sha256"), "caveat": r.caveat} for r, lab in zip(runs, labels)],
        "samples": grid.samples,
        "titles": sorted({s["book"] for s in grid.samples if s["book"]}),
        "credit": CREDIT_NOTE,
        "note": "scores are per_sample.csv values; null = infinite PSNR (exact fill)",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    grid.image.save(out)
    side.write_text(json.dumps(sidecar, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return out, side, sel


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=list(DEFAULT_RUNS), help="run_eval folders, one column each")
    ap.add_argument("--data-root", default=None, help="sample folder (default: the runs' data.root)")
    ap.add_argument("--ids", default=None, help="comma-separated sample ids")
    ap.add_argument("--background", default=None, help=f"comma-separated types: {', '.join(BACKGROUNDS)}")
    ap.add_argument("--where", action="append", default=None, metavar="EXPR",
                    help="filter, repeatable: KEY<v, KEY>v, KEY<=v, KEY>=v (KEY may be a gap KEY-KEY)")
    ap.add_argument("--sort", default=None, metavar="KEY", help="RUN:MASK:METRIC or a gap KEY-KEY")
    ap.add_argument("--order", default=None, choices=("worst", "best"), help="with --sort (default worst)")
    count = ap.add_mutually_exclusive_group()
    count.add_argument("--top", type=int, default=None, help="first N after --sort")
    count.add_argument("--random", type=int, default=None, help="seeded random N")
    count.add_argument("--per-background", type=int, default=None, help="N per background type")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--masks", default=None, help="comma-separated inference masks (default: all)")
    ap.add_argument("--metrics", default=None, help=f"scores under each tile (default lpips,mae); from {', '.join(METRICS)}")
    ap.add_argument("--crop", default="text", choices=("text", "full"), help="square around the text, or the whole crop")
    ap.add_argument("--pad", type=int, default=32, help="px around the evaluation region for --crop text")
    ap.add_argument("--tile", type=int, default=256, help="tile size in px")
    ap.add_argument("--labels", default=None, help="comma-separated column names, one per run")
    ap.add_argument("--title", default=None, help="title line (default: the masks and the selection rule)")
    ap.add_argument("--name", default=None, help=f"file name under {DEFAULT_OUT_DIR}/ (default grid)")
    ap.add_argument("--out", default=None, help="PNG path (must be gitignored); overrides --name")
    ap.add_argument("--debug", action="store_true", help=f"{DEBUG_SAMPLES} samples, text crop, {DEFAULT_OUT_DIR}/debug.png")
    return ap


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    out, side, sel = run(args, argv)
    print(f"{len(sel.ids)} samples ({sel.rule}) -> {out}  (+ {side.name})")


if __name__ == "__main__":
    main()
