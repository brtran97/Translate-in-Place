"""CPU tests for the residual-text score (src/eval/residual_text.py) and the real-page runner
(src/experiments/inpainting/real_pages.py). Mock Manga109, a tiny fake OpenMantra, Telea / white fill,
and stub detector / OCR: no checkpoint or licensed data needed."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.eval import residual_text as rt
from src.experiments.inpainting import background_count as bc
from src.experiments.inpainting import real_pages as rpg
from tests.test_background_count import _fake_openmantra

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- counting and gate

def test_count_chars_classes():
    assert rt.count_chars("あア漢Ａ1ー") == (6, 0)        # kana, kanji, full-width A (NFKC), digit, prolonged mark
    assert rt.count_chars("！？…・") == (0, 6)          # NFKC turns … into three dots
    assert rt.count_chars("　 \n") == (0, 0)
    assert rt.count_chars("") == rt.count_chars(None) == (0, 0)


def test_gate_by_overlap_raw_pixels_and_fraction():
    g = rt.Gate(overlap=0.5, raw_level=127, min_raw_px=10)
    box = (0, 0, 10, 10)
    assert rt.overlaps(box, (5, 0, 30, 30))          # half of the smaller box
    assert not rt.overlaps(box, (6, 0, 30, 30))
    assert g.passes(box, True, 0) and g.passes(box, False, 10) and not g.passes(box, False, 9)
    assert rt.Gate(min_raw_px=10, min_raw_frac=0.5).raw_threshold(box) == 50
    with pytest.raises(ValueError):
        rt.Gate.from_cfg({"min_raw_pixels": 3})
    raw = np.zeros((20, 20), np.uint8)
    raw[2:4, 2:7] = 200
    raw[5, 5] = 127                                    # not above the level
    assert rt.raw_px(raw, box, 127) == 10


def test_ungated_region_scores_zero_but_keeps_raw_and_ocr():
    raw = np.zeros((40, 40), np.uint8)
    raw[0:3, 0:3] = 255
    g = rt.Gate(min_raw_px=100)
    (s,) = rt.score_output([(0, 0, 20, 20)], ["あいう"], [], raw, g)
    assert s["gated_out"] == 0 and s["letters_out"] == 0
    assert s["ocr_letters_out"] == 3 and s["raw_px_out"] == 9
    (s,) = rt.score_output([(0, 0, 20, 20)], ["あいう!"], [(0, 0, 15, 15)], raw, g)
    assert s["gated_out"] == 1 and s["overlap_out"] == 1 and (s["letters_out"], s["punct_out"]) == (3, 1)
    # capped at the region's input counts: a few dots can't leave more text than the region had
    (s,) = rt.score_output([(0, 0, 20, 20)], ["それはそうだ!!"], [(0, 0, 15, 15)], raw, g,
                           [{"letters_in": 2, "punct_in": 6}])
    assert (s["letters_out_uncapped"], s["letters_out"], s["punct_out"]) == (6, 2, 2)


def test_page_hole_needs_uint8_mask():
    from src.pipeline.types import TextRegion
    regions = [TextRegion(bbox=(10, 10, 30, 30))]
    text = np.zeros((50, 50), bool)
    text[15:20, 15:20] = True
    with pytest.raises(TypeError):  # the trap: build_mask tests > 127, a bool mask would give no hole
        rpg.page_hole("pixel", regions, text, (50, 50))
    u8 = text.astype(np.uint8) * 255
    assert rpg.page_hole("pixel", regions, u8, (50, 50)).sum() == 25
    assert rpg.page_hole("pixel_dil2", regions, u8, (50, 50)).sum() == 81
    assert rpg.page_hole("box", regions, u8, (50, 50)).sum() == 400
    with pytest.raises(ValueError):
        rpg.page_hole("tight", regions, u8, (50, 50))


def test_ratio_of_sums_bootstrap():
    num, den = np.array([1.0, 2.0]), np.array([2.0, 2.0])
    W = np.array([[2, 0], [0, 2], [1, 1]], float)
    point, reps = rpg._ratio_reps(num, den, W)
    assert point == 0.75 and np.allclose(reps, [0.5, 1.0, 0.75])
    point, reps = rpg._ratio_reps(num, None, W)  # per page
    assert point == 1.5 and np.allclose(reps, [1.0, 2.0, 1.5])
    _, reps = rpg._ratio_reps(num, np.array([0.0, 2.0]), np.array([[2, 0]], float))
    assert not np.isfinite(reps).all()  # zero denominator -> no interval


def test_cached_detector_keep_raw(tmp_path):
    class Model:
        device = "cpu"
        calls = 0

        def detect_with_raw(self, img):
            from src.pipeline.types import TextRegion
            Model.calls += 1
            m = np.zeros(img.shape[:2], np.uint8)
            m[2:5, 3:6] = 255
            return [TextRegion(bbox=(1, 1, 9, 9))], m, m // 2

    page = bc.PageRef("openmantra", "b", 1, "", ())
    img = np.zeros((12, 15, 3), np.uint8)
    plain = bc.CachedDetector({"weights": str(tmp_path / "w.pt")}, tmp_path / "c")
    plain.model = Model()
    plain(page, img)                                     # cached without the raw mask
    with pytest.raises(ValueError):
        plain.full(page, img)
    det = bc.CachedDetector({"weights": str(tmp_path / "w.pt")}, tmp_path / "c", keep_raw=True)
    det.model = Model()
    blocks, text, raw = det.full(page, img)              # old file has no raw -> a miss, recomputed
    assert (det.hits, det.misses) == (0, 1) and raw.dtype == np.uint8 and raw.max() == 127
    det.model = None
    b2, t2, r2 = det.full(page, img)
    assert det.hits == 1 and b2 == blocks and (r2 == raw).all() and (t2 == text).all()
    assert plain(page, img)[0] == blocks                 # the plain detector reads the new file too


# ---------------------------------------------------------------- page list

@pytest.fixture(scope="module")
def roots(tmp_path_factory):
    from src.data.mock_manga109 import generate
    base = tmp_path_factory.mktemp("realpages")
    generate(base / "m109", n_books=10, n_pages=4, seed=0)
    (base / "om").mkdir()
    _fake_openmantra(base / "om")
    ann = json.loads((base / "om" / "annotation.json").read_text())
    blank = np.full((300, 200, 3), 255, np.uint8)  # a page without bubbles (OpenMantra has 5)
    cv2.imwrite(str(base / "om" / "images/book/ja/002.jpg"), blank)
    ann[0]["pages"].append({"page_index": 2, "image_paths": {"ja": "images/book/ja/002.jpg"}, "frame": [], "text": []})
    (base / "om" / "annotation.json").write_text(json.dumps(ann))
    m = yaml.safe_load((REPO / "configs/data/manga109.yaml").read_text())
    m["root"] = str(base / "m109")
    (base / "manga109.yaml").write_text(yaml.safe_dump(m))
    return base


def _rp(roots: Path, tmp: Path) -> dict:
    rp = rpg.load_config(REPO / "configs/data/real_pages.yaml")
    rp.update(manga109_config=str(roots / "manga109.yaml"), openmantra_root=str(roots / "om"),
              cache_dir=str(tmp / "cache"), page_list=str(tmp / "pages.csv"))
    rp["selection"]["manga109"]["per_title"] = 2
    rp["gate"]["min_raw_px"] = 5
    rp["debug"]["manga109_pages"] = 1
    return rp


def test_freeze_is_seeded_and_complete(roots, tmp_path):
    rp = _rp(roots, tmp_path)
    a, b = rpg.freeze(rp), rpg.freeze(rp)
    assert a == b
    om = [r for r in a if r["dataset"] == "openmantra"]
    m109 = [r for r in a if r["dataset"] == "manga109"]
    assert len(om) == 3
    books = {r["book"] for r in m109}
    assert len(m109) == 2 * len(books) and books  # per_title from each test title
    text = rpg.list_text(a)
    assert text.splitlines()[0] == "dataset,book,page"
    Path(rp["page_list"]).write_text(text)
    rows, sha = rpg.read_list(rp["page_list"])
    assert rows == a and sha == rpg.text_sha(text)
    with pytest.raises(ValueError):
        rp["selection"]["manga109"]["per_title"] = 99
        rpg.freeze(rp)
    with pytest.raises(ValueError):  # debug/tune pages never come from the evaluation split
        rp["tune"]["manga109_split"] = "test"
        rpg.side_pages(rp, "tune")


# ---------------------------------------------------------------- end to end with stubs

class StubDetector:
    """Input detector: blocks are the dataset's own boxes; text = dark pixels in them; raw = the same."""
    sha, devices, hits, misses = "stub", {}, 0, 0

    def __init__(self, rp):
        self.rp = rp
        self.model = None

    def _boxes(self, ref):
        if ref.dataset == "openmantra":
            from tests.test_background_count import _om_blocks
            return [] if ref.index == 2 else _om_blocks(ref)
        ds, _ = rpg._manga109(self.rp)
        page = next(p for p in ds.pages(ref.book) if p.index == ref.index)
        return [(t.xmin, t.ymin, t.xmax, t.ymax) for t in page.text_boxes]

    def full(self, ref, img):
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        text = np.zeros(g.shape, bool)
        blocks = self._boxes(ref)
        for x0, y0, x1, y1 in blocks:
            sub = g[y0:y1, x0:x1]
            text[y0:y1, x0:x1] = sub < 128 if sub.mean() >= 128 else sub >= 128
        return blocks, text, text.astype(np.uint8) * 255


def stub_out_det(img):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return [], ((g < 100) * 255).astype(np.uint8)


class StubOCR:
    """One 'character' per 40 dark pixels in the crop."""

    def read(self, img, regions):
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        for r in regions:
            x0, y0, x1, y1 = r.bbox
            r.text_ja = "あ" * int((g[y0:y1, x0:x1] < 100).sum() // 40)


def _ids(rp):
    return [r for r in rpg.freeze(rp)]


def _run(rp, tmp, inpainter="telea", name=None):
    icfg = {"inpainter": {"name": inpainter}, "inference_masks": ["pixel", "pixel_dil2", "box"],
            "metrics": {"pred_outside_tol": 2}, "seed": 0}
    ids = _ids(rp)
    out = tmp / (name or f"{inpainter}_real")
    rpg.run(icfg, rp, out, ids, rpg.text_sha(rpg.list_text(ids)), "test", "cpu",
            det=StubDetector(rp), ocr=StubOCR(), out_det=stub_out_det, log=lambda *a: None)
    return out, ids


def test_run_end_to_end(roots, tmp_path):
    rp = _rp(roots, tmp_path)
    out, ids = _run(rp, tmp_path)
    rec = yaml.safe_load((out / "config.yaml").read_text())
    assert rec["complete"] is True and rec["inpainter_record"]["name"] == "telea"
    with open(out / "per_page.csv", newline="") as f:
        pages = list(csv.DictReader(f))
    with open(out / "per_region.csv", newline="") as f:
        regions = list(csv.DictReader(f))
    assert len(pages) == 3 * len(ids)  # every page x mask, also the page without regions
    empty = [p for p in pages if p["dataset"] == "openmantra" and p["page"] == "2"]
    assert len(empty) == 3 and all(p["n_regions"] == "0" for p in empty)
    assert not {"x0", "y0", "x1", "y1", "box", "text", "text_in", "text_out"} & set(regions[0])  # nothing licensed
    assert all(int(p["pred_outside_maxdiff"]) <= 2 for p in pages)
    summ = json.loads((out / "summary.json").read_text())
    om_box = summ["results"]["openmantra"]["box"]
    assert om_box["n_pages"] == 3 and om_box["n_pages_with_regions"] == 2
    assert om_box["letters_in"] == sum(int(r["letters_in"]) for r in regions
                                       if r["dataset"] == "openmantra" and r["inference_mask"] == "box") > 0
    for p in pages:  # every inference mask, pixel ones included, makes a hole on a page with regions
        assert (int(p["hole_px"]) > 0) == (int(p["n_regions"]) > 0)
    by_key = {}
    for r in regions:  # the input reference doesn't depend on the mask
        by_key.setdefault((r["dataset"], r["book"], r["page"], r["region_id"]), set()).add(
            (r["letters_in"], r["punct_in"], r["raw_px_in"]))
    assert all(len(v) == 1 for v in by_key.values())
    assert summ["n_pages_with_regions_but_empty_pixel_hole"] == 0
    jl = [json.loads(line) for line in (out / "outputs" / "regions.jsonl").read_text().splitlines()]
    assert len(jl) == len(regions) and {"box", "text_in", "text_out"} <= set(jl[0])
    assert (out / "outputs" / "box" / "openmantra_book_000.png").is_file()
    with pytest.raises(FileExistsError):
        _run(rp, tmp_path)


def test_compare_and_its_guards(roots, tmp_path):
    rp = _rp(roots, tmp_path)
    a, _ = _run(rp, tmp_path, "telea")
    b, _ = _run(rp, tmp_path, "white_fill")
    s = rpg.compare([a, b], tmp_path / "cmp", n_boot=50)
    assert [r["name"] for r in s["runs"]] == ["telea_real", "white_fill_real"]
    with open(tmp_path / "cmp" / "table.csv", newline="") as f:
        table = list(csv.DictReader(f))
    assert {r["dataset"] for r in table} == {"openmantra", "manga109"}
    assert any(r["metric"] == "residual_ratio" and r["background"] == "all" for r in table)
    with open(tmp_path / "cmp" / "comparisons.csv", newline="") as f:
        assert {r["kind"] for r in csv.DictReader(f)} == {"run", "mask"}
    # a run that didn't finish is refused
    cfg = yaml.safe_load((b / "config.yaml").read_text())
    (b / "config.yaml").write_text(yaml.safe_dump({**cfg, "complete": False}))
    with pytest.raises(ValueError, match="not a complete run"):
        rpg.compare([a, b], tmp_path / "cmp2", n_boot=10)
    (b / "config.yaml").write_text(yaml.safe_dump(cfg))
    # other holes or another detector are refused
    text = (b / "per_page.csv").read_text().splitlines()
    head, row = text[0].split(","), text[1].split(",")
    row[head.index("hole_px")] = "999999"
    (b / "per_page.csv").write_text("\n".join([text[0], ",".join(row), *text[2:]]) + "\n")
    with pytest.raises(ValueError, match="hole_px"):
        rpg.compare([a, b], tmp_path / "cmp3", n_boot=10)
    (b / "config.yaml").write_text(yaml.safe_dump({**cfg, "detector_sha256": "other"}))
    with pytest.raises(ValueError, match="detector_sha256"):
        rpg.compare([a, b], tmp_path / "cmp4", n_boot=10)


def test_hand_check_is_blind(roots, tmp_path):
    rp = _rp(roots, tmp_path)
    a, ids = _run(rp, tmp_path, "telea")
    b, _ = _run(rp, tmp_path, "white_fill")
    Path(rp["page_list"]).write_text(rpg.list_text(ids))
    sheet = tmp_path / "sheet"
    res = rpg.check_make(rp, [a, b], sheet, n_per_dataset=10, seed=0)
    debug_om = {(r["book"], r["page"]) for r in rpg.side_pages(rp, "debug") if r["dataset"] == "openmantra"}
    key = json.loads((sheet / "key.json").read_text())
    assert not debug_om & {(t["book"], int(t["page"])) for t in key["tiles"].values() if t["dataset"] == "openmantra"}
    with open(sheet / "labels.csv", newline="") as f:
        labels = list(csv.DictReader(f))
    assert list(labels[0]) == ["tile_id", "label"] and len(labels) == res["n_tiles"] > 0
    assert sorted(sheet.glob("sheet_*.jpg"))
    with pytest.raises(ValueError):  # not labeled yet
        rpg.check_score(sheet, tmp_path / "hc.json")
    for i, r in enumerate(labels):
        r["label"] = "t0mx"[i % 4]
    with open(sheet / "labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["tile_id", "label"])
        w.writeheader()
        w.writerows(labels)
    out = rpg.check_score(sheet, tmp_path / "hc.json")
    assert sum(out["counts"].values()) == len(labels)
    assert out["recall_t"]["n"] == sum(r["label"] == "t" for r in labels)


# ---------------------------------------------------------------- review fixes (PR #19)

def test_cap_at_letters_in_zero():
    raw = np.full((20, 20), 255, np.uint8)
    (s,) = rt.score_output([(0, 0, 20, 20)], ["それはそうだけど"], [], raw, rt.Gate(min_raw_px=5),
                           [{"letters_in": 0, "punct_in": 6}])  # a dots-only region read as a sentence
    assert s["gated_out"] == 1 and s["letters_out_uncapped"] == 8 and s["letters_out"] == 0
    with pytest.raises(ValueError):
        rt.score_output([(0, 0, 20, 20)], ["あ"], [], raw, rt.Gate(), [])


def test_limit_per_dataset_rejects_nonpositive():
    ids = [{"dataset": "openmantra", "book": "b", "page": i} for i in range(3)]
    assert rpg.limit_per_dataset(ids, None) == ids and len(rpg.limit_per_dataset(ids, 2)) == 2
    for n in (0, -1):
        with pytest.raises(ValueError):
            rpg.limit_per_dataset(ids, n)


def test_box_only_run_finishes(roots, tmp_path):
    rp = _rp(roots, tmp_path)
    ids = rpg.freeze(rp)
    out = tmp_path / "box_only"
    s = rpg.run({"inpainter": {"name": "telea"}, "inference_masks": ["box"]}, rp, out, ids,
                rpg.text_sha(rpg.list_text(ids)), "test", "cpu", det=StubDetector(rp), ocr=StubOCR(),
                out_det=stub_out_det, log=lambda *a: None)
    assert set(s["results"]["openmantra"]) == {"box"}
    assert yaml.safe_load((out / "config.yaml").read_text())["complete"] is True


def test_failed_image_write_raises(roots, tmp_path, monkeypatch):
    rp = _rp(roots, tmp_path)
    monkeypatch.setattr(rpg.cv2, "imwrite", lambda *a, **k: False)  # what OpenCV does on a full disk or quota
    with pytest.raises(OSError, match="could not write"):
        _run(rp, tmp_path)
    assert yaml.safe_load((tmp_path / "telea_real" / "config.yaml").read_text())["complete"] is False


def test_sfx_blocks_are_dropped(roots, tmp_path):
    rp = _rp(roots, tmp_path)
    ref = next(r for r in rpg.resolve(rp, rpg.freeze(rp)) if r.dataset == "openmantra" and r.index == 0)
    blocks = StubDetector(rp)._boxes(ref)
    x0, y0, x1, y1 = blocks[0]
    coo = [np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.int32)]  # covers the first block entirely
    pi = rpg.prepare_page(ref, StubDetector(rp), StubOCR(), rp, coo, None)
    assert pi.n_sfx == 1 and pi.region_ids == [str(i) for i in range(1, len(blocks))]


def test_compare_blank_when_no_interval_and_device_check(roots, tmp_path):
    rp = _rp(roots, tmp_path)
    a, _ = _run(rp, tmp_path, "telea")
    b, _ = _run(rp, tmp_path, "white_fill")
    rpg.compare([a, b], tmp_path / "cmp", n_boot=50)
    with open(tmp_path / "cmp" / "comparisons.csv", newline="") as f:
        comps = list(csv.DictReader(f))
    for c in comps:  # excludes_zero is blank exactly where there is no interval
        assert (c["ci_low"] == "") == (c["excludes_zero"] == "")
        if c["excludes_zero"] == "":
            assert c["favours"] == ""
    cfg = yaml.safe_load((b / "config.yaml").read_text())
    cfg["detector_devices"]["output"] = {"cpu": 9}  # CUDA failed at load in this run only
    (b / "config.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="detector devices differ"):
        rpg.compare([a, b], tmp_path / "cmp2", n_boot=10)


def test_check_score_needs_exact_labels(roots, tmp_path):
    rp = _rp(roots, tmp_path)
    a, ids = _run(rp, tmp_path, "telea")
    b, _ = _run(rp, tmp_path, "white_fill")
    Path(rp["page_list"]).write_text(rpg.list_text(ids))
    sheet = tmp_path / "sheet"
    rpg.check_make(rp, [a, b], sheet, n_per_dataset=10, seed=0)
    with open(sheet / "labels.csv", newline="") as f:
        labels = list(csv.DictReader(f))
    key = json.loads((sheet / "key.json").read_text())
    assert [r["tile_id"] for r in labels] == [str(i) for i in range(1, len(labels) + 1)] == sorted(key["tiles"], key=int)
    pages_in_order = [(key["tiles"][r["tile_id"]]["book"], key["tiles"][r["tile_id"]]["page"]) for r in labels]
    assert pages_in_order != sorted(pages_in_order)  # shuffled, not page by page

    def write(rows):
        with open(sheet / "labels.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["tile_id", "label"])
            w.writeheader()
            w.writerows(rows)
    filled = [{**r, "label": "t"} for r in labels]
    write(filled[1:])  # a deleted row
    with pytest.raises(ValueError, match="missing"):
        rpg.check_score(sheet, tmp_path / "hc.json")
    write(filled + filled[:1])  # a duplicated row
    with pytest.raises(ValueError, match="more than once"):
        rpg.check_score(sheet, tmp_path / "hc.json")
    write(filled)
    out = rpg.check_score(sheet, tmp_path / "hc.json")
    assert out["recall_t"]["n"] == out["recall_t_letters"]["n"] == len(labels)
    assert out["recall_t_letters"]["k"] <= out["recall_t"]["k"] and set(out["by_mask"]) <= {"pixel", "pixel_dil2", "box"}  # few mock pages: not every combo is drawn
    # --overwrite leaves no stale sheets; a run on another page list is refused
    (sheet / "sheet_99.jpg").write_bytes(b"x")
    rpg.check_make(rp, [a, b], sheet, n_per_dataset=10, seed=0, overwrite=True)
    assert not (sheet / "sheet_99.jpg").exists()
    Path(rp["page_list"]).write_text(rpg.list_text(ids[:-1]))
    with pytest.raises(ValueError, match="page-list SHA-256"):
        rpg.check_make(rp, [a, b], sheet, n_per_dataset=10, seed=0, overwrite=True)


def test_limited_run_records_its_own_page_list(roots, tmp_path, monkeypatch):
    rp = _rp(roots, tmp_path)
    ids = rpg.freeze(rp)
    Path(rp["page_list"]).write_text(rpg.list_text(ids))
    cfg = tmp_path / "rp.yaml"
    cfg.write_text(yaml.safe_dump(rp, allow_unicode=True))
    seen = {}

    def fake_run(icfg, rp_, out_dir, ids_, sha, source, device, **kw):
        seen.update(ids=ids_, sha=sha, source=source)
        return {"n_pages": {}, "environment": {"device": device}, "results": {}}
    monkeypatch.setattr(rpg, "run", fake_run)
    rpg.main(["run", "--config", str(REPO / "configs/inpainting/telea.yaml"), "--real-config", str(cfg),
              "--limit-per-dataset", "1", "--out-dir", str(tmp_path / "x")])
    full_sha = rpg.read_list(rp["page_list"])[1]
    assert len(seen["ids"]) == 2 and seen["sha"] == rpg.text_sha(rpg.list_text(seen["ids"])) != full_sha
    assert "first 1 per dataset" in seen["source"]
