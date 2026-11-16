"""CPU tests for the pipeline: pure stages, plus a plumbing run with stub models.

The real-model test is skipped unless RUN_SLOW=1 (needs downloaded weights and data).
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from src.pipeline.inpaint import TeleaInpainter
from src.pipeline.masks import box_mask, build_mask
from src.pipeline.order import reading_order
from src.pipeline.run_pipeline import PageInput, Pipeline, gt_recall, mark_sfx
from src.pipeline.typeset import expand_box, fit_text, typeset
from src.pipeline.types import TextRegion

FONT = "data/fonts/ComicNeue-Bold.ttf"  # falls back to Pillow's default font if missing


def R(x0, y0, x1, y1, **kw):
    return TextRegion(bbox=(x0, y0, x1, y1), **kw)


# ------------------------------------------------------------------ masks

def test_box_mask_and_dilation():
    regions = [R(10, 10, 20, 30)]
    m = build_mask(regions, (50, 50), mode="box")
    assert m[10:30, 10:20].min() == 255 and m.sum() == 255 * 10 * 20
    md = build_mask(regions, (50, 50), mode="box", dilate_px=2)
    assert md[8:32, 8:22].min() == 255 and md[7, 7] == 0


def test_pixel_mask_restricted_to_boxes():
    pixel = np.full((50, 50), 255, np.uint8)  # detector says "everything is text"
    m = build_mask([R(10, 10, 20, 20)], (50, 50), mode="pixel", pixel_mask=pixel)
    assert m.sum() == 255 * 100  # only inside the kept box


def test_sfx_regions_left_out_of_mask():
    regions = [R(0, 0, 10, 10), R(20, 20, 30, 30, is_sfx=True)]
    m = build_mask(regions, (40, 40), mode="box")
    assert m[0:10, 0:10].min() == 255 and m[20:30, 20:30].max() == 0
    assert build_mask(regions, (40, 40), mode="box", exclude_sfx=False)[20:30, 20:30].min() == 255


def test_bad_mask_mode_and_missing_pixel_mask():
    with pytest.raises(ValueError):
        build_mask([], (5, 5), mode="ellipse")
    with pytest.raises(ValueError):
        build_mask([], (5, 5), mode="pixel", pixel_mask=None)


# ------------------------------------------------------------------ reading order

def test_reading_order_rows_then_right_to_left():
    top_left, top_right = R(0, 0, 50, 100), R(200, 10, 250, 90)
    bottom_left, bottom_right = R(0, 300, 50, 400), R(200, 290, 250, 410)
    ordered = reading_order([bottom_left, top_left, bottom_right, top_right])
    assert ordered == [top_right, top_left, bottom_right, bottom_left]
    assert [r.order for r in ordered] == [0, 1, 2, 3]


# ------------------------------------------------------------------ typesetting

def test_fit_text_shrinks_for_longer_text():
    short, _ = fit_text("Hi!", 120, 80, FONT)
    long, lines = fit_text("This is a much longer sentence that needs wrapping.", 120, 80, FONT)
    assert long < short
    assert len(lines) > 1


def test_fit_text_terminates_when_nothing_fits():
    size, lines = fit_text("Supercalifragilisticexpialidocious " * 5, 20, 20, FONT, min_size=10)
    assert size == 10 and lines


def test_typeset_draws_only_inside_expanded_box():
    img = np.full((200, 200, 3), 255, np.uint8)
    r = R(80, 80, 120, 120, text_en="Hello there")
    out = typeset(img, [r], FONT, box_expand=0.2)
    x0, y0, x1, y1 = expand_box(r.bbox, 0.2, 200, 200)
    changed = (out != img).any(axis=2)
    assert changed.any() and r.typeset_size is not None
    assert not changed[:y0].any() and not changed[y1:].any()
    assert not changed[:, :x0].any() and not changed[:, x1:].any()


def test_typeset_skips_sfx_and_empty():
    img = np.full((100, 100, 3), 255, np.uint8)
    regions = [R(10, 10, 50, 50, text_en="BOOM", is_sfx=True), R(60, 60, 90, 90, text_en="")]
    assert (typeset(img, regions, FONT) == img).all()


# ------------------------------------------------------------------ helpers

def test_region_json_roundtrip():
    r = R(1, 2, 3, 4, vertical=False, lines=[[[1, 2], [3, 4]]], text_ja="あ", text_en="ah", order=5)
    assert TextRegion.from_dict(json.loads(json.dumps(r.to_dict(), ensure_ascii=False))) == r


def test_mark_sfx_and_gt_recall():
    regions = [R(0, 0, 10, 10), R(50, 50, 60, 60)]
    poly = np.array([[45, 45], [70, 45], [70, 70], [45, 70]], np.int32)
    mark_sfx(regions, [poly], (100, 100))
    assert [r.is_sfx for r in regions] == [False, True]
    assert gt_recall(regions, [(0, 0, 10, 10), (80, 80, 90, 90)]) == 0.5
    assert gt_recall(regions, None) is None


def test_gt_recall_bubble_box_contains_text_box():
    # OpenMantra boxes the whole bubble; the detector boxes only the text inside it.
    bubble = (0, 0, 100, 200)
    assert gt_recall([R(30, 40, 60, 160)], [bubble]) == 1.0
    assert gt_recall([R(95, 0, 120, 30)], [bubble]) == 0.0  # barely touching: not a match


# ------------------------------------------------------------------ plumbing with stub models

class GTDetector:
    """Returns given boxes as detections, with a pixel mask covering dark pixels in them."""

    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, img):
        regions = [R(*b) for b in self.boxes]
        dark = (img.mean(axis=2) < 128).astype(np.uint8) * 255
        return regions, np.where(box_mask(regions, img.shape[:2]) > 0, dark, 0).astype(np.uint8)


class EchoOCR:
    def read(self, img, regions):
        for r in regions:
            r.text_ja = f"テキスト{r.order}"


class FakeTranslator:
    def translate(self, texts):
        return [f"TEXT {t[-1]}" for t in texts]


def test_pipeline_plumbing_on_mock_page(tmp_path):
    from src.data.manga109 import Manga109
    from src.data.mock_manga109 import generate
    generate(tmp_path / "m109", n_books=1, n_pages=1, seed=1, width=600, height=420)
    page = next(Manga109(tmp_path / "m109").iter_pages())
    boxes = [(t.xmin, t.ymin, t.xmax, t.ymax) for t in page.text_boxes]
    assert boxes, "mock page should have text"

    pipe = Pipeline(GTDetector(boxes), EchoOCR(), FakeTranslator(), TeleaInpainter(),
                    mask_cfg={"mode": "pixel", "dilate": 2}, typeset_cfg={"font": FONT})
    out = tmp_path / "run"
    summary = pipe.run([PageInput(name="p0", image_path=page.image_path, gt_boxes=boxes)], out, log=lambda *_: None)

    files = {p.name for p in (out / "p0").iterdir()}
    assert files == {"00_input.png", "01_detections.png", "02_mask.png", "03_inpainted.png",
                     "04_final.png", "regions.json"}
    regions = json.loads((out / "p0" / "regions.json").read_text(encoding="utf-8"))
    assert len(regions) == len(boxes)
    assert all(r["text_en"].startswith("TEXT") and r["typeset_size"] for r in regions)
    assert summary["pages"][0]["gt_recall"] == 1.0
    assert set(json.loads((out / "timings.json").read_text())["p0"]) == {
        "detect", "order", "ocr", "translate", "mask", "inpaint", "typeset"}


# ------------------------------------------------------------------ data loaders

def test_openmantra_loader(tmp_path):
    from src.data.openmantra import load_openmantra
    ann = [{"book_title": "b", "pages": [{"page_index": 0, "image_paths": {"ja": "images/b/ja/000.jpg"},
            "frame": [], "text": [{"x": 1, "y": 2, "w": 3, "h": 4, "text_ja": "あ", "text_en": "a", "text_zh": "啊"}]}]}]
    (tmp_path / "annotation.json").write_text(json.dumps(ann, ensure_ascii=False), encoding="utf-8")
    [p] = load_openmantra(tmp_path)
    assert (p.book, p.index) == ("b", 0) and p.image_path.endswith("images/b/ja/000.jpg")
    b = p.bubbles[0]
    assert (b.xmin, b.ymin, b.xmax, b.ymax, b.text_en) == (1, 2, 4, 6, "a")


def test_coo_polygons(tmp_path):
    from src.data.manga109 import load_coo_polygons
    (tmp_path / "annotations_COO").mkdir()
    (tmp_path / "annotations_COO" / "B.xml").write_text(
        '<book title="B"><pages><page index="3" width="10" height="10">'
        '<onomatopoeia id="1" x0="1" y0="1" x1="5" y1="1" x2="5" y2="5" x3="1" y3="5">ドン</onomatopoeia>'
        '</page></pages></book>', encoding="utf-8")
    polys = load_coo_polygons(tmp_path, "B")
    assert list(polys) == [3] and polys[3][0].shape == (4, 2)
    assert load_coo_polygons(tmp_path, "Missing") == {}


# ------------------------------------------------------------------ real models (slow)

@pytest.mark.skipif(not os.environ.get("RUN_SLOW"), reason="set RUN_SLOW=1 to run with real models")
def test_real_pipeline_one_page(tmp_path):
    import yaml
    from src.pipeline.device import resolve_device
    from src.pipeline.run_pipeline import build_pipeline, select_pages
    cfg = yaml.safe_load(Path("configs/pipeline/baseline.yaml").read_text())
    pages = select_pages({"openmantra": cfg["inputs"]["openmantra"]}, seed=0, n_override=1)
    summary = build_pipeline(cfg, resolve_device("auto")).run(pages, tmp_path, log=lambda *_: None)
    assert summary["pages"][0]["n_regions"] > 0
    assert (tmp_path / pages[0].name / "04_final.png").exists()


def test_punctuation_only_bubbles_pass_through():
    from src.pipeline.translate import needs_translation, passthrough
    assert not needs_translation("．．．") and not needs_translation("！？") and not needs_translation("")
    assert needs_translation("あ") and needs_translation("漢") and needs_translation("ア")
    assert passthrough("．．．！") == "...!"
