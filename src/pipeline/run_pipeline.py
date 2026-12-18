"""Run the full pipeline on a few pages and save every stage's output.

detect -> reading order -> OCR -> translate -> mask -> inpaint -> typeset

Outputs go to results/pipeline/<run_name>/ (gitignored: pages are licensed data):
    config.yaml, summary.json, timings.json
    <page>/00_input.png 01_detections.png 02_mask.png 03_inpainted.png 04_final.png regions.json

Usage:
    python -m src.pipeline.run_pipeline --config configs/pipeline/baseline.yaml --run-name demo
    python -m src.pipeline.run_pipeline --debug                      # 1 page, quick check
    python -m src.pipeline.run_pipeline --images page1.jpg page2.png # your own pages
    python -m src.pipeline.run_pipeline --images page.png --inpainter c4               # our fine-tuned LaMa (C4)
    python -m src.pipeline.run_pipeline --images page.png --inpainter c4 --dilate 0    # tight mask, where C4 helps most
    python -m src.pipeline.run_pipeline --config configs/pipeline/final.yaml --quality best   # Hy-MT3 + context
    python -m src.pipeline.run_pipeline --config configs/pipeline/final.yaml --quality fast   # distilled Sugoi (local only)
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.pipeline.detect import TextDetector
from src.pipeline.inpaint import Inpainter
from src.pipeline.masks import box_mask, build_mask
from src.pipeline.ocr import OCR
from src.pipeline.order import reading_order
from src.pipeline.translate import Translator
from src.pipeline.typeset import typeset
from src.pipeline.types import TextRegion

STAGES = ("detect", "order", "ocr", "translate", "mask", "inpaint", "typeset")

REPO = Path(__file__).resolve().parents[2]
# --inpainter presets: the inpainter block of each Exp. 1 condition config, so weights and SHA-256 pins have one
# source. C3/C4 come from the Hugging Face Hub: python scripts/download_models.py --finetuned
INPAINTER_PRESETS = {
    "big-lama": "configs/inpainting/big_lama.yaml",   # C1, zero-shot big-lama: the default in the pipeline configs
    "c3": "configs/inpainting/c3.yaml",               # big-lama fine-tuned on our synthetic crops, random masks
    "c4": "configs/inpainting/c4.yaml",               # same, text masks: best with tight masks (--dilate 0)
    "telea": "configs/inpainting/telea.yaml",         # OpenCV Telea, no weights
}


def inpainter_preset(name: str) -> dict:
    """The `inpainter` block for an --inpainter preset name (weights path and SHA-256 pin included)."""
    if name not in INPAINTER_PRESETS:
        raise ValueError(f"unknown inpainter {name!r}; choose from {sorted(INPAINTER_PRESETS)}")
    block = yaml.safe_load((REPO / INPAINTER_PRESETS[name]).read_text(encoding="utf-8"))["inpainter"]
    return {**block, "preset": name}


@dataclass
class PageInput:
    name: str                                            # output folder name
    image_path: str
    gt_boxes: list[tuple[int, int, int, int]] | None = None  # ground-truth text boxes, if the dataset has them
    sfx_polygons: list[np.ndarray] | None = None         # annotated sound effects (Manga109 COO)


@dataclass
class PageResult:
    regions: list[TextRegion]
    detections: np.ndarray
    mask: np.ndarray
    inpainted: np.ndarray
    final: np.ndarray
    timings: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------- helpers

def read_rgb(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_rgb(path: Path, img: np.ndarray) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else img)


def mark_sfx(regions: Sequence[TextRegion], polygons: Sequence[np.ndarray] | None,
             shape: tuple[int, int], thresh: float = 0.5) -> None:
    """Flag regions whose box is at least `thresh` covered by an annotated sound effect."""
    if not polygons:
        return
    sfx = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(sfx, list(polygons), 255)
    for r in regions:
        x0, y0, x1, y1 = r.bbox
        area = max(1, (x1 - x0) * (y1 - y0))
        r.is_sfx = bool((sfx[y0:y1, x0:x1] > 0).sum() / area >= thresh)


def gt_recall(regions: Sequence[TextRegion], gt_boxes: Sequence[tuple[int, int, int, int]],
              thresh: float = 0.5) -> float | None:
    """Fraction of ground-truth boxes matched by some detection. None without GT.

    A GT box matches a detection when their intersection is at least `thresh` of the
    *smaller* box. Datasets differ in box size (OpenMantra boxes the whole bubble, the
    detector boxes the text), so plain IoU or GT coverage would undercount.
    """
    if not gt_boxes:
        return None

    def area(b):
        return max(1, (b[2] - b[0]) * (b[3] - b[1]))

    hits = 0
    for g in gt_boxes:
        for r in regions:
            d = r.bbox
            inter = max(0, min(g[2], d[2]) - max(g[0], d[0])) * max(0, min(g[3], d[3]) - max(g[1], d[1]))
            if inter >= thresh * min(area(g), area(d)):
                hits += 1
                break
    return hits / len(gt_boxes)


def draw_detections(img: np.ndarray, regions: Sequence[TextRegion],
                    gt_boxes: Sequence[tuple[int, int, int, int]] | None = None) -> np.ndarray:
    """Ground truth in green (thin), detections in blue (SFX in orange), reading order numbered."""
    vis = img.copy()
    for x0, y0, x1, y1 in gt_boxes or []:
        cv2.rectangle(vis, (x0, y0), (x1 - 1, y1 - 1), (0, 170, 0), 1)
    for r in regions:
        x0, y0, x1, y1 = r.bbox
        color = (255, 140, 0) if r.is_sfx else (0, 0, 255)
        cv2.rectangle(vis, (x0, y0), (x1 - 1, y1 - 1), color, 2)
        label = str(r.order)
        cv2.putText(vis, label, (x0 + 2, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 4)
        cv2.putText(vis, label, (x0 + 2, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return vis


# ---------------------------------------------------------------- pipeline

class Pipeline:
    def __init__(self, detector: TextDetector, ocr: OCR, translator: Translator, inpainter: Inpainter,
                 mask_cfg: dict, typeset_cfg: dict):
        self.detector, self.ocr, self.translator, self.inpainter = detector, ocr, translator, inpainter
        self.mask_cfg, self.typeset_cfg = mask_cfg, typeset_cfg

    def run_page(self, img: np.ndarray, page: PageInput | None = None) -> PageResult:
        t: dict[str, float] = {}
        shape = img.shape[:2]

        s = time.perf_counter()
        regions, pixel_mask = self.detector.detect(img)
        t["detect"] = time.perf_counter() - s
        mark_sfx(regions, page.sfx_polygons if page else None, shape)

        s = time.perf_counter()
        regions = reading_order(regions)
        t["order"] = time.perf_counter() - s

        s = time.perf_counter()
        self.ocr.read(img, regions)
        t["ocr"] = time.perf_counter() - s

        s = time.perf_counter()
        todo = [r for r in regions if not r.is_sfx]
        for r, en in zip(todo, self.translator.translate([r.text_ja for r in todo])):
            r.text_en = en
        t["translate"] = time.perf_counter() - s

        s = time.perf_counter()
        mask = build_mask(regions, shape, mode=self.mask_cfg.get("mode", "pixel"), pixel_mask=pixel_mask,
                          dilate_px=self.mask_cfg.get("dilate", 0),
                          exclude_sfx=self.mask_cfg.get("exclude_sfx", True))
        t["mask"] = time.perf_counter() - s

        s = time.perf_counter()
        inpainted = self.inpainter.inpaint(img, mask)
        t["inpaint"] = time.perf_counter() - s

        s = time.perf_counter()
        final = typeset(inpainted, regions, self.typeset_cfg.get("font"),
                        box_expand=self.typeset_cfg.get("box_expand", 0.2),
                        min_size=self.typeset_cfg.get("min_size", 10),
                        max_size=self.typeset_cfg.get("max_size", 48))
        t["typeset"] = time.perf_counter() - s

        detections = draw_detections(img, regions, page.gt_boxes if page else None)
        return PageResult(regions, detections, mask, inpainted, final, t)

    def run(self, pages: Sequence[PageInput], out_dir: Path, log=print) -> dict:
        """Run every page, write per-stage outputs, return the run summary."""
        out_dir.mkdir(parents=True, exist_ok=True)
        summary, timings = [], {}
        for page in pages:
            img = read_rgb(page.image_path)
            res = self.run_page(img, page)
            d = out_dir / page.name
            d.mkdir(parents=True, exist_ok=True)
            for fname, arr in [("00_input.png", img), ("01_detections.png", res.detections),
                               ("02_mask.png", res.mask), ("03_inpainted.png", res.inpainted),
                               ("04_final.png", res.final)]:
                write_rgb(d / fname, arr)
            (d / "regions.json").write_text(
                json.dumps([r.to_dict() for r in res.regions], ensure_ascii=False, indent=2), encoding="utf-8")
            recall = gt_recall(res.regions, page.gt_boxes)
            summary.append(dict(page=page.name, image=page.image_path, n_regions=len(res.regions),
                                n_sfx=sum(r.is_sfx for r in res.regions),
                                n_gt=len(page.gt_boxes) if page.gt_boxes else None, gt_recall=recall))
            timings[page.name] = {k: round(v, 3) for k, v in res.timings.items()}
            rec = f" recall={recall:.2f}" if recall is not None else ""
            log(f"  {page.name}: {len(res.regions)} regions{rec}  "
                + " ".join(f"{k}={v:.1f}s" for k, v in res.timings.items()))
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (out_dir / "timings.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")
        return {"pages": summary, "timings": timings}


# ---------------------------------------------------------------- inputs and stage construction

def select_pages(cfg: dict, seed: int, n_override: int | None = None) -> list[PageInput]:
    """Pick a few pages with text from each configured dataset, deterministically from `seed`."""
    rng = random.Random(seed)
    pages: list[PageInput] = []
    om = cfg.get("openmantra")
    if om:
        from src.data.openmantra import load_openmantra
        cands = [p for p in load_openmantra(om["root"]) if len(p.bubbles) >= om.get("min_bubbles", 3)]
        for p in rng.sample(cands, min(n_override or om["n_pages"], len(cands))):
            pages.append(PageInput(name=f"openmantra_{p.book}_{p.index:03d}", image_path=p.image_path,
                                   gt_boxes=[(b.xmin, b.ymin, b.xmax, b.ymax) for b in p.bubbles]))
    m109 = cfg.get("manga109")
    if m109:
        from src.data.manga109 import Manga109, load_coo_polygons, split_books
        ds = Manga109(m109["root"])
        test_books = split_books(ds.books(), seed=m109.get("split_seed", 0))[m109.get("split", "test")]
        cands = [p for p in ds.iter_pages(test_books) if len(p.text_boxes) >= m109.get("min_text_boxes", 3)]
        for p in rng.sample(cands, min(n_override or m109["n_pages"], len(cands))):
            coo = load_coo_polygons(m109["root"], p.book).get(p.index, [])
            pages.append(PageInput(name=f"manga109_{p.book}_{p.index:03d}", image_path=p.image_path,
                                   gt_boxes=[(t.xmin, t.ymin, t.xmax, t.ymax) for t in p.text_boxes],
                                   sfx_polygons=coo))
    return pages


def build_pipeline(cfg: dict, device: str) -> Pipeline:
    from src.pipeline.detect import ComicTextDetector
    from src.pipeline.inpaint import build_inpainter
    from src.pipeline.ocr import MangaOCR
    from src.pipeline.translate import build_translator

    d, o, tr, inp = cfg["detector"], cfg["ocr"], cfg["translator"], cfg["inpainter"]
    detector = ComicTextDetector(d["weights"], repo_dir=d["repo_dir"], device=device,
                                 input_size=d.get("input_size", 1024), conf_thresh=d.get("conf_thresh", 0.4))
    ocr = MangaOCR(o["model"], device=device)
    translator = build_translator(tr, device)
    inpainter, cfg["inpainter_record"] = build_inpainter(inp, device)  # holds LaMa's SHA-256
    return Pipeline(detector, ocr, translator, inpainter, cfg["mask"], cfg["typeset"])


def apply_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    """Apply the command-line overrides (--device, --seed, --quality, --inpainter, --mask, --dilate) to a config."""
    if args.device:
        cfg["device"] = args.device
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.quality:
        if "quality" not in cfg["translator"]:
            raise SystemExit(f"{args.config} has no translation presets; use configs/pipeline/final.yaml")
        cfg["translator"]["quality"] = args.quality
    if args.inpainter:
        cfg["inpainter"] = inpainter_preset(args.inpainter)
    if args.mask:
        cfg["mask"]["mode"] = args.mask
    if args.dilate is not None:
        if args.dilate < 0:
            raise SystemExit("--dilate must be 0 or more")
        cfg["mask"]["dilate"] = args.dilate
    return cfg


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/pipeline/baseline.yaml")
    ap.add_argument("--run-name", default=None, help="output folder under results/pipeline/ (default: config name)")
    ap.add_argument("--images", nargs="+", help="run on these image files instead of the configured datasets")
    ap.add_argument("--n-pages", type=int, default=None, help="pages per dataset (overrides the config)")
    ap.add_argument("--device", default=None, help="auto | cpu | mps | cuda (overrides the config)")
    ap.add_argument("--seed", type=int, default=None, help="page-selection seed (overrides the config)")
    ap.add_argument("--debug", action="store_true", help="1 page from the first dataset, for a quick check")
    ap.add_argument("--quality", default=None,
                    help="translation preset from the config, e.g. nllb | best | fast (configs/pipeline/final.yaml)")
    ap.add_argument("--inpainter", default=None, choices=sorted(INPAINTER_PRESETS),
                    help="text removal model (overrides the config): big-lama (default), c3 or c4 (ours, from the "
                         "Hugging Face Hub: scripts/download_models.py --finetuned), telea")
    ap.add_argument("--mask", default=None, choices=["pixel", "box"],
                    help="inpainting mask (overrides the config): the detector's pixel text mask, or its boxes")
    ap.add_argument("--dilate", type=int, default=None,
                    help="grow the mask by this many pixels (overrides the config; default 5, 0 = tight)")
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()

    # Show only warnings and errors from libraries. Configuring the root handler first also
    # turns comic-text-detector's import-time logging.basicConfig(level=INFO) into a no-op.
    import logging
    handler = logging.StreamHandler()
    handler.setLevel(logging.WARNING)
    logging.basicConfig(handlers=[handler], level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2"):  # Hugging Face's HTTP client logs every request at INFO
        logging.getLogger(noisy).setLevel(logging.WARNING)

    cfg = apply_overrides(yaml.safe_load(Path(args.config).read_text()), args)
    seed = cfg.get("seed", 0)
    random.seed(seed)
    np.random.seed(seed)

    from src.pipeline.device import resolve_device
    device = resolve_device(cfg.get("device", "auto"))
    cfg["resolved_device"] = device

    if args.images:
        pages = [PageInput(name=Path(p).stem, image_path=p) for p in args.images]
    else:
        pages = select_pages(cfg["inputs"], seed, n_override=1 if args.debug else args.n_pages)
    if args.debug:
        pages = pages[:1]
    run_name = args.run_name or ("debug" if args.debug else Path(args.config).stem)
    out_dir = Path("results/pipeline") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg["pages"] = [p.name for p in pages]
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))

    print(f"device={device} seed={seed} pages={len(pages)} -> {out_dir}")
    s = time.perf_counter()
    pipeline = build_pipeline(cfg, device)
    print(f"models loaded in {time.perf_counter() - s:.1f}s")
    # Rewrite the config now that it holds the inpainter record (checkpoint SHA-256).
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    pipeline.run(pages, out_dir)
    print(f"done: {out_dir}")


if __name__ == "__main__":
    main()
