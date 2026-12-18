"""Example sheet: one page through the whole pipeline, plus a close-up of text removal by model and mask.

Top row:    the original page | text removed (first --inpainters model, the pipeline's default mask) |
            the English page for each --quality mode.
Bottom row: one region close up: the original, then each inpainter (rows) with each mask (columns):
            tight pixel mask, pixel mask dilated 5 px, box.

The region is chosen by rule (`--region auto`): the one where the first two inpainters differ most under the
tight mask, so the close-up shows a difference by construction (like every selected figure, decision log E1-26);
`--region N` picks the region with reading-order index N instead. The sidecar JSON records the rule and choice.

Usage (the README image: one OpenMantra page, CC BY-NC 4.0, credited on the sheet):
    python -m src.pipeline.example_sheet --image data/openmantra/images/tencho_isoro/ja/005.jpg \\
        --jpg docs/img/example_sheet.jpg
    # with ButterJZ's Hy-MT3 server running (README "Translation quality modes"): add the best column
    python -m src.pipeline.example_sheet --image ... --quality nllb best --jpg docs/img/example_sheet.jpg

Writes results/pipeline/example_sheet/<page>/sheet.png and sheet.json (gitignored), and --jpg if given.
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from src.pipeline.masks import build_mask
from src.pipeline.order import reading_order
from src.pipeline.run_pipeline import INPAINTER_PRESETS, REPO, inpainter_preset, read_rgb
from src.pipeline.typeset import typeset

MASKS = [("tight pixel mask", "pixel", 0), ("pixel mask + 5 px", "pixel", 5), ("box mask", "box", 0)]
LABELS = {"big-lama": "big-lama (zero-shot)", "c3": "C3 (ours, random masks)", "c4": "C4 (ours, text masks)",
          "telea": "Telea (OpenCV)"}
QUALITY_LABELS = {"nllb": "English: NLLB-600M (--quality nllb)", "best": "English: Hy-MT3-7B (--quality best)",
                  "fast": "English: distilled Sugoi (--quality fast)"}
CREDIT = ("Page: OpenMantra dataset (Hinami et al., AAAI 2021), {book}, page {page}, CC BY-NC 4.0. "
          "Japanese text removed and English typeset by Translate-in-Place.")
CREDIT_OTHER = "Page: {name}. Japanese text removed and English typeset by Translate-in-Place."


def page_identity(path: str | Path, credit: str | None = None) -> tuple[str, str]:
    """(output folder name, credit line) for a page. OpenMantra pages (.../images/<book>/ja/<page>.jpg) get the
    dataset's credit; any other page gets a neutral line, or --credit (add the source's own credit there)."""
    p = Path(path)
    parts = p.parts
    if len(parts) >= 4 and parts[-2] == "ja" and parts[-4] == "images":
        book = parts[-3]
        return f"{book}_{p.stem}", credit or CREDIT.format(book=book, page=p.stem)
    return p.stem, credit or CREDIT_OTHER.format(name=p.name)


def crop_box(bbox, shape, pad_frac: float = 0.35, min_pad: int = 24) -> tuple[int, int, int, int]:
    """The region's box grown by pad_frac of its longer side (at least min_pad px), clipped to the page."""
    x0, y0, x1, y1 = bbox
    pad = max(min_pad, int(pad_frac * max(x1 - x0, y1 - y0)))
    h, w = shape
    return max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)


def pick_region(regions, outputs: dict, names: list[str], region: str):
    """The close-up region: by reading-order index, or 'auto' = largest mean |difference| between the first two
    inpainters' tight-mask outputs inside the region's box (the largest box if only one inpainter is shown)."""
    cands = [r for r in regions if not r.is_sfx and r.text_ja.strip()]
    if not cands:
        raise SystemExit("no text regions found on this page")
    if region != "auto":
        hit = [r for r in cands if r.order == int(region)]
        if not hit:
            raise SystemExit(f"no text region with reading-order index {region}; have {[r.order for r in cands]}")
        return hit[0], f"region {region} (chosen by hand)"
    if len(names) < 2:
        return max(cands, key=lambda r: r.width * r.height), "largest text region"
    a, b = outputs[(names[0], MASKS[0][0])], outputs[(names[1], MASKS[0][0])]

    def diff(r):
        x0, y0, x1, y1 = r.bbox
        return float(np.abs(a[y0:y1, x0:x1].astype(np.int16) - b[y0:y1, x0:x1].astype(np.int16)).mean())
    best = max(cands, key=diff)
    return best, (f"auto: the region where {names[0]} and {names[1]} differ most under the tight mask "
                  f"(mean |difference| {diff(best):.1f} of 255)")


def _font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def _fit_h(img: np.ndarray, height: int) -> Image.Image:
    im = Image.fromarray(img)
    return im.resize((max(1, round(im.width * height / im.height)), height), Image.LANCZOS)


def compose(top: list[tuple[str, np.ndarray]], grid_rows: list[tuple[str, list[np.ndarray]]],
            crop_orig: np.ndarray, col_labels: list[str], credit: str, title: str,
            page_h: int = 900, crop_h: int = 420) -> Image.Image:
    """Lay out the sheet: labelled page panels on top, the close-up grid below, the credit at the bottom."""
    m, lab = 24, 34
    f_title, f_lab, f_small = _font(30), _font(22), _font(18)
    pages = [(t, _fit_h(img, page_h)) for t, img in top]
    top_w = sum(p.width for _t, p in pages) + m * (len(pages) + 1)
    crops = [(t, [_fit_h(c, crop_h) for c in cs]) for t, cs in grid_rows]
    orig = _fit_h(crop_orig, crop_h)
    cw = max([orig.width] + [c.width for _t, cs in crops for c in cs])
    row_lab_w = 240
    grid_w = m + cw + m + row_lab_w + len(col_labels) * (cw + m)
    width = max(top_w, grid_w)
    grid_h = lab + len(crops) * (crop_h + m)
    height = m + 44 + lab + page_h + 2 * m + 30 + grid_h + m + 40
    sheet = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(sheet)
    d.text((m, m), title, fill="black", font=f_title)
    y, x = m + 44, m
    for t, p in pages:
        d.text((x, y), t, fill="black", font=f_lab)
        sheet.paste(p, (x, y + lab))
        x += p.width + m
    y += lab + page_h + 2 * m
    d.text((m, y), "Close-up: text removal by model and mask", fill="black", font=f_lab)
    y += 30
    d.text((m, y), "original", fill="black", font=f_small)
    sheet.paste(orig, (m, y + lab))
    gx = m + cw + m + row_lab_w
    for j, cl in enumerate(col_labels):
        d.text((gx + j * (cw + m), y), cl, fill="black", font=f_small)
    for i, (t, cs) in enumerate(crops):
        ry = y + lab + i * (crop_h + m)
        d.text((m + cw + m, ry + crop_h // 2 - 10), t, fill="black", font=f_small)
        for j, c in enumerate(cs):
            sheet.paste(c, (gx + j * (cw + m), ry))
    d.text((m, height - m - 22), credit, fill=(80, 80, 80), font=f_small)
    return sheet


def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, help="the page (an OpenMantra page for anything you publish)")
    ap.add_argument("--config", default="configs/pipeline/final.yaml", help="pipeline config with --quality presets")
    ap.add_argument("--quality", nargs="+", default=["nllb"], help="translation modes, one English page each")
    ap.add_argument("--inpainters", nargs="+", default=["big-lama", "c4"], choices=sorted(INPAINTER_PRESETS),
                    help="inpainter presets for the close-up rows; the first one also makes the top row")
    ap.add_argument("--credit", default=None, help="credit line for the page (default: OpenMantra's, by path)")
    ap.add_argument("--region", default="auto", help="'auto' or a reading-order index (see sheet.json)")
    ap.add_argument("--device", default=None, help="auto | cpu | mps | cuda (overrides the config)")
    ap.add_argument("--out", default="results/pipeline/example_sheet", help="output root (gitignored)")
    ap.add_argument("--jpg", default=None, help="also write a downscaled JPEG here (the README image)")
    ap.add_argument("--jpg-width", type=int, default=1600)
    args = ap.parse_args(argv)

    import logging  # warnings and errors only, as in run_pipeline (also silences the detector's INFO logging)
    handler = logging.StreamHandler()
    handler.setLevel(logging.WARNING)
    logging.basicConfig(handlers=[handler], level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    from src.pipeline.detect import ComicTextDetector
    from src.pipeline.device import resolve_device
    from src.pipeline.inpaint import build_inpainter
    from src.pipeline.ocr import MangaOCR
    from src.pipeline.translate import build_translator

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    device = resolve_device(args.device or cfg.get("device", "auto"))
    if "quality" not in cfg["translator"]:
        raise SystemExit(f"{args.config} has no translation presets; use configs/pipeline/final.yaml")
    img = read_rgb(args.image)
    shape = img.shape[:2]
    page = Path(args.image)
    name, credit = page_identity(page, args.credit)
    out_dir = Path(args.out) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device} -> {out_dir}")

    d = cfg["detector"]
    detector = ComicTextDetector(d["weights"], repo_dir=d["repo_dir"], device=device,
                                 input_size=d.get("input_size", 1024), conf_thresh=d.get("conf_thresh", 0.4))
    regions, pixel_mask = detector.detect(img)
    regions = reading_order(regions)
    ocr = MangaOCR(cfg["ocr"]["model"], device=device)
    ocr.read(img, regions)
    del detector, ocr  # free their memory before LaMa and the translators load

    masks = {label: build_mask(regions, shape, mode=mode, pixel_mask=pixel_mask, dilate_px=px,
                               exclude_sfx=cfg["mask"].get("exclude_sfx", True)) for label, mode, px in MASKS}
    default = (cfg["mask"].get("mode", "pixel"), cfg["mask"].get("dilate", 5))
    same = [label for label, mode, px in MASKS if (mode, px) == default]  # the config's mask is usually "+ 5 px"
    default_mask = None if same else build_mask(regions, shape, mode=default[0], pixel_mask=pixel_mask,
                                                dilate_px=default[1], exclude_sfx=cfg["mask"].get("exclude_sfx", True))
    outputs, records = {}, {}
    for n in args.inpainters:
        inp, records[n] = build_inpainter(inpainter_preset(n), device)
        for label, _mode, _px in MASKS:
            outputs[(n, label)] = inp.inpaint(img, masks[label])
        if n == args.inpainters[0]:
            removed = outputs[(n, same[0])] if same else inp.inpaint(img, default_mask)
        del inp

    tcfg = cfg["typeset"]
    finals, translations = [], {}
    for q in args.quality:
        tr = build_translator({**cfg["translator"], "quality": q}, device)
        rs = copy.deepcopy(regions)
        todo = [r for r in rs if not r.is_sfx]
        for r, en in zip(todo, tr.translate([r.text_ja for r in todo])):
            r.text_en = en
        translations[q] = [{"order": r.order, "text_ja": r.text_ja, "text_en": r.text_en} for r in todo]
        final = typeset(removed, rs, tcfg.get("font"), box_expand=tcfg.get("box_expand", 0.2),
                        min_size=tcfg.get("min_size", 10), max_size=tcfg.get("max_size", 48))
        finals.append((QUALITY_LABELS.get(q, f"English: --quality {q}"), final))
        del tr  # one translator in memory at a time

    region, rule = pick_region(regions, outputs, args.inpainters, args.region)
    cb = crop_box(region.bbox, shape)
    x0, y0, x1, y1 = cb
    marked = img.copy()
    t = max(3, shape[0] // 300)
    marked[y0:y0 + t, x0:x1] = marked[y1 - t:y1, x0:x1] = (220, 30, 30)
    marked[y0:y1, x0:x0 + t] = marked[y0:y1, x1 - t:x1] = (220, 30, 30)
    top = [("Original (Japanese); red: close-up", marked),
           (f"Text removed: {LABELS.get(args.inpainters[0], args.inpainters[0])}", removed)] + finals
    grid = [(LABELS.get(n, n), [outputs[(n, label)][y0:y1, x0:x1] for label, _m, _p in MASKS])
            for n in args.inpainters]
    sheet = compose(top, grid, img[y0:y1, x0:x1], [label for label, _m, _p in MASKS], credit,
                    title="Translate-in-Place: detect, read, translate, remove the text, typeset the English")
    sheet.save(out_dir / "sheet.png")
    record = {
        "image": str(args.image), "config": args.config, "quality": args.quality, "inpainters": records,
        "default_mask": {k: cfg["mask"].get(k) for k in ("mode", "dilate")},
        "close_up_masks": [{"label": label, "mode": mode, "dilate": px} for label, mode, px in MASKS],
        "region": {"order": region.order, "bbox": list(region.bbox), "crop": list(cb), "rule": rule},
        "translations": translations, "device": device, "git_commit": git_commit(), "credit": credit,
    }
    (out_dir / "sheet.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.jpg:
        small = sheet.resize((args.jpg_width, round(sheet.height * args.jpg_width / sheet.width)), Image.LANCZOS)
        Path(args.jpg).parent.mkdir(parents=True, exist_ok=True)
        small.save(args.jpg, quality=85, optimize=True)
        print(f"wrote {args.jpg} ({Path(args.jpg).stat().st_size / 1024:.0f} KB)")
    print(f"done: {out_dir / 'sheet.png'}  ({rule})")


if __name__ == "__main__":
    main()
