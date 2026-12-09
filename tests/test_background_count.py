"""CPU tests for the background count (src/experiments/inpainting/background_count.py) and the
count-based hand-check sampling. Mock Manga109, a tiny fake OpenMantra and a stub detector: no
checkpoint or licensed data needed."""

import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.data.background import LABELS
from src.data.background_check import sample_from_count
from src.experiments.inpainting import background_count as bc

REPO = Path(__file__).resolve().parents[1]


class StubDetector:
    """Blocks = the given boxes; text = the minority polarity inside each block (dark strokes on
    a light block, light strokes on a dark one), as a real detector marks both."""
    sha, device = "stub", "cpu"

    def __init__(self, blocks_for=None):
        self.blocks_for = blocks_for or (lambda page: [b for _, b in page.boxes])
        self.hits = self.misses = 0

    def __call__(self, page, img):
        self.misses += 1
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        text = np.zeros(g.shape, bool)
        blocks = self.blocks_for(page)
        for x0, y0, x1, y1 in blocks:
            sub = g[y0:y1, x0:x1]
            if sub.size:
                text[y0:y1, x0:x1] = sub < 128 if sub.mean() >= 128 else sub >= 128
        return blocks, text


# ---------------------------------------------------------------- regions and valid masks

def test_valid_excludes_text_other_boxes_and_coo():
    page = bc.PageRef("manga109", "b", 0, "", (("a", (10, 10, 60, 60)), ("b", (50, 10, 90, 40))))
    regions = bc.page_regions(page, [], (100, 100), margin=0)
    text = np.zeros((100, 100), bool)
    text[30, 30] = True
    coo = [np.array([[12, 50], [20, 50], [20, 58], [12, 58]], np.int32)]
    va, vb = bc.valid_masks(regions, text, coo, dilate_px=2)
    assert va.shape == (50, 50) and vb.shape == (30, 40)
    assert not va[28 - 10:33 - 10, 28 - 10:33 - 10].any()  # text dilated 2 px
    assert va[35 - 10, 35 - 10]
    assert not va[10 - 10:40 - 10, 50 - 10:60 - 10].any()  # overlap with box b
    assert not vb[0:30, 0:10].any()  # ...and the same overlap seen from b
    assert not va[50 - 10, 15 - 10]  # inside the COO polygon
    assert va[45 - 10, 15 - 10]


def test_margin_grows_and_clips():
    page = bc.PageRef("manga109", "b", 0, "", (("a", (2, 5, 20, 30)),))
    (r,) = bc.page_regions(page, [], (40, 40), margin=8)
    assert r.box == (2, 5, 20, 30) and r.rect == (0, 0, 28, 38)


def test_openmantra_blocks_go_to_the_smallest_bubble():
    bubbles = (("0", (0, 0, 100, 100)), ("1", (40, 40, 80, 80)), ("2", (200, 200, 300, 300)))
    blocks = [(45, 45, 55, 70), (5, 5, 20, 20), (10, 10, 30, 90), (400, 400, 410, 410)]
    m = bc.match_blocks(bubbles, blocks)
    assert m["1"] == [(45, 45, 55, 70)]
    assert m["0"] == [(5, 5, 20, 20), (10, 10, 30, 90)]
    assert m["2"] == []
    page = bc.PageRef("openmantra", "b", 0, "", bubbles)
    regs = {r.region_id: r for r in bc.page_regions(page, blocks, (500, 500), margin=0)}
    assert regs["0"].box == (5, 5, 30, 90) and regs["0"].n_blocks == 2
    assert regs["2"].box is None


def test_too_small_and_undetected_rows():
    img = np.full((60, 60, 3), 250, np.uint8)
    regions = [bc.Region("manga109", "b", 0, "a", (0, 0, 10, 10), (0, 0, 10, 10)),
               bc.Region("manga109", "b", 0, "c", (0, 0, 60, 60), (0, 0, 60, 60)),
               bc.Region("openmantra", "b", 0, "0", None)]
    valids = [np.ones((10, 10), bool), np.ones((60, 60), bool), None]
    rows = bc.classify_regions(img, regions, valids, {}, 0.01)
    assert [r["label"] for r in rows] == ["too_small", "white", "undetected"]
    assert rows[1]["box_area"] == 3600 and rows[1]["colour"] == 0


# ---------------------------------------------------------------- end to end

def _fake_openmantra(root: Path) -> None:
    rng = np.random.default_rng(0)
    pages = []
    for i in range(2):
        img = np.full((300, 200, 3), 255, np.uint8)
        img[150:, :] = 20  # dark lower half
        cv2.ellipse(img, (100, 70), (70, 50), 0, 0, 360, (0, 0, 0), 2)
        for y in range(45, 95, 12):
            img[y:y + 5, 95:105] = 0  # "text" in the bubble
        img[200:260, 60:70] = 255  # white "text" on the dark area
        img = np.clip(img.astype(int) + rng.integers(-2, 3, img.shape), 0, 255).astype(np.uint8)
        rel = f"images/book/ja/{i:03d}.jpg"
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / rel), img)
        pages.append({"page_index": i, "image_paths": {"ja": rel}, "frame": [],
                      "text": [{"x": 30, "y": 20, "w": 140, "h": 100, "text_ja": "あ", "text_en": "a"},
                               {"x": 40, "y": 180, "w": 60, "h": 100, "text_ja": "い", "text_en": "i"},
                               {"x": 150, "y": 160, "w": 40, "h": 40, "text_ja": "う", "text_en": "u"}]})
    (root / "annotation.json").write_text(json.dumps([{"book_title": "book", "pages": pages}]), encoding="utf-8")


def _om_blocks(page):
    # tight blocks for bubbles 0 and 1, none for bubble 2 (-> undetected)
    return [(70, 35, 130, 105), (40, 185, 95, 275)]


@pytest.fixture(scope="module")
def roots(tmp_path_factory):
    from src.data.mock_manga109 import generate
    base = tmp_path_factory.mktemp("bgcount")
    generate(base / "m109", n_books=10, n_pages=3, seed=0)
    (base / "om").mkdir()
    _fake_openmantra(base / "om")
    m = yaml.safe_load((REPO / "configs/data/manga109.yaml").read_text())
    m["root"] = str(base / "m109")
    (base / "manga109.yaml").write_text(yaml.safe_dump(m))
    return base


def _cfg(roots: Path, out: Path) -> dict:
    cfg = bc.load_config(REPO / "configs/data/background_count.yaml")
    cfg.update(manga109_config=str(roots / "manga109.yaml"), openmantra_root=str(roots / "om"),
               out_root=str(out), cache_dir=str(out.parent / "cache"))
    return cfg


class _Both(StubDetector):
    def __init__(self):
        super().__init__(lambda p: _om_blocks(p) if p.dataset == "openmantra" else [b for _, b in p.boxes])


def test_run_end_to_end(roots, tmp_path):
    out = tmp_path / "run"
    res = bc.run(_cfg(roots, out), det=_Both(), log=lambda *a: None)
    rec = yaml.safe_load((out / "config.yaml").read_text())
    assert rec["complete"] is True and rec["detector_sha256"] == "stub"
    with open(out / "per_region.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert not {"x0", "y0", "x1", "y1", "xmin", "xmax"} & set(rows[0])  # no coordinates in git
    summ = json.loads((out / "summary.json").read_text())
    pages = bc.list_pages(_cfg(roots, out), "manga109")
    assert summ["manga109"]["n_regions"] == sum(len(p.boxes) for p in pages)
    for d, s in summ.items():
        assert sum(s["counts"].values()) == s["n_regions"] == sum(r["dataset"] == d for r in rows)
    om = {r["region_id"]: r for r in rows if r["dataset"] == "openmantra" and r["page"] == "0"}
    assert om["0"]["label"] == "white"   # bubble interior, text masked out
    assert om["1"]["label"] == "dark_fill"  # white text on the dark area, masked out
    assert om["2"]["label"] == "undetected"
    assert summ["openmantra"]["counts"]["undetected"] == 2
    assert res["summary"] == summ
    with pytest.raises(FileExistsError):
        bc.run(_cfg(roots, out), det=_Both(), log=lambda *a: None)


def test_cached_detector_round_trip(tmp_path, monkeypatch):
    det = bc.CachedDetector({"weights": str(tmp_path / "missing.pt")}, tmp_path / "cache")

    class Model:
        device = "cpu"

        def detect_with_raw(self, img):
            from src.pipeline.types import TextRegion
            m = np.zeros(img.shape[:2], np.uint8)
            m[3:7, 5:9] = 255
            return [TextRegion(bbox=(1, 2, 30, 40), vertical=True, lines=[], language="ja", font_size=10.0)], m, m

    det.model = Model()
    page = bc.PageRef("openmantra", "b", 3, "", ())
    img = np.zeros((20, 37, 3), np.uint8)
    b1, t1 = det(page, img)
    det.model = None  # a second call must not need the model
    b2, t2 = det(page, img)
    assert b1 == b2 == [(1, 2, 30, 40)] and (t1 == t2).all() and t2.sum() == 16 and t2.shape == (20, 37)
    assert (det.hits, det.misses) == (1, 1)


# ---------------------------------------------------------------- corrected shares and sampling

def _hand(spec):
    return [(p, t) for p, ts in spec.items() for t, k in ts.items() for _ in range(k)]


WORKED = {"white": {"white": 24, "line_art": 1},
          "screentone": {"screentone": 18, "line_art": 5, "white": 2},
          "line_art": {"line_art": 15, "white": 5, "screentone": 3, "dark_fill": 2},
          "dark_fill": {"dark_fill": 20, "screentone": 4, "line_art": 1}}


def test_correct_shares_worked_example():
    s = bc.correct_shares({"white": 700, "screentone": 120, "line_art": 150, "dark_fill": 30}, _hand(WORKED))
    assert s["white"] == pytest.approx(0.7116)
    assert s["screentone"] == pytest.approx(0.1092)
    assert s["line_art"] == pytest.approx(0.1432)
    assert s["dark_fill"] == pytest.approx(0.036)


def test_correct_shares_perfect_classifier_is_raw():
    s = bc.correct_shares({"white": 3, "screentone": 1, "line_art": 0, "dark_fill": 0},
                          [("white", "white"), ("screentone", "screentone")])
    assert s == {"white": 0.75, "screentone": 0.25, "line_art": 0.0, "dark_fill": 0.0}


def test_correct_shares_needs_labels_for_every_used_bucket():
    with pytest.raises(ValueError, match="screentone"):
        bc.correct_shares({"white": 3, "screentone": 1}, [("white", "white")])


def test_wilson():
    lo, hi = bc.wilson(25, 25)
    assert lo == pytest.approx(0.867, abs=1e-3) and hi == 1.0
    lo, hi = bc.wilson(18, 25)
    assert lo < 0.72 < hi


def test_sample_from_count_stratified_and_fills_shortfall():
    rows = [{"label": lab, "dataset": d, "i": f"{lab}{d}{i}"}
            for lab in LABELS for d in ("manga109", "openmantra") for i in range(40)
            if not (lab == "dark_fill" and d == "openmantra" and i >= 5)]
    # dark_fill has only a few OpenMantra regions; Manga109 makes up the rest
    picked = sample_from_count(rows, 25, np.random.default_rng(0))
    c = Counter((r["label"], r["dataset"]) for r in picked)
    assert c[("white", "openmantra")] == 12 and c[("white", "manga109")] == 13
    n_om_dark = sum(r["label"] == "dark_fill" and r["dataset"] == "openmantra" for r in rows)
    assert c[("dark_fill", "openmantra")] == n_om_dark and c[("dark_fill", "manga109")] == 25 - n_om_dark
    assert len({r["i"] for r in picked}) == len(picked) == 100
    assert [r["label"] for r in picked] != sorted(r["label"] for r in picked)  # shuffled across labels
    assert picked == sample_from_count(rows, 25, np.random.default_rng(0))


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _run_dir(tmp_path, regions, complete=True):
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.yaml").write_text(yaml.safe_dump({"complete": complete}))
    _write_csv(run / "per_region.csv", regions)
    return run


def _reg(ds, i, lab, area=100):
    return {"dataset": ds, "book": "b", "page": "0", "region_id": str(i), "label": lab, "box_area": area}


def _lab(ds, i, pred, true):
    return {"id": i, "dataset": ds, "book": "b", "page": "0", "region_id": str(i), "pred": pred, "true": true}


def test_correct_writes_files(tmp_path):
    regions = [_reg("openmantra", i, lab, a) for i, (lab, a) in
               enumerate([("white", 100)] * 7 + [("screentone", 50)] * 3 + [("too_small", 9)])]
    run = _run_dir(tmp_path, regions)
    _write_csv(tmp_path / "labels.csv", [_lab("openmantra", 0, "white", "w"), _lab("openmantra", 7, "screentone", "l"),
                                          _lab("openmantra", 8, "screentone", "s"), _lab("openmantra", 9, "screentone", "x"),
                                          _lab("openmantra", 1, "white", "")])
    out = bc.correct(run, tmp_path / "labels.csv", n_boot=200)
    assert (out["n_used"], out["n_unclear"], out["n_blank"]) == (3, 1, 1)
    cnt = out["datasets"]["openmantra"]["count"]
    assert cnt["white"]["raw"] == 0.7 and cnt["white"]["corrected"] == 0.7
    assert cnt["line_art"]["corrected"] == pytest.approx(0.15)
    lo, hi = cnt["screentone"]["ci95"]
    assert 0.0 <= lo <= 0.15 <= hi <= 0.3
    assert cnt["white"]["ci95"] is None  # the white bucket can't vary: no fake [0.7, 0.7]
    # floor: white's precision at its Wilson lower bound for 1/1
    assert cnt["white"]["floor"] == pytest.approx(0.7 * bc.wilson(1, 1)[0], abs=1e-4)
    assert out["agreement"]["white"]["all_agree"] is True
    with open(run / "hand_labels.csv", newline="", encoding="utf-8") as f:
        hand = list(csv.DictReader(f))
    assert [h["true"] for h in hand] == ["white", "line_art", "screentone", "x", ""]
    assert "x0" not in hand[0] and "area" not in hand[0]
    # the committed hand_labels.csv is itself a valid labels file
    again = bc.correct(run, run / "hand_labels.csv", n_boot=200)
    assert again["datasets"] == out["datasets"]


def test_correct_rejects_typos_other_runs_and_incomplete_runs(tmp_path):
    regions = [_reg("openmantra", 0, "white"), _reg("openmantra", 1, "screentone")]
    run = _run_dir(tmp_path, regions)
    _write_csv(tmp_path / "typo.csv", [_lab("openmantra", 0, "white", "lineart")])
    with pytest.raises(ValueError, match="lineart"):
        bc.correct(run, tmp_path / "typo.csv", n_boot=10)
    _write_csv(tmp_path / "other.csv", [_lab("openmantra", 1, "line_art", "l")])  # label differs in this run
    with pytest.raises(ValueError, match="different run"):
        bc.correct(run, tmp_path / "other.csv", n_boot=10)
    _write_csv(tmp_path / "missing.csv", [_lab("openmantra", 5, "white", "w")])
    with pytest.raises(ValueError, match="missing"):
        bc.correct(run, tmp_path / "missing.csv", n_boot=10)
    (run / "config.yaml").write_text(yaml.safe_dump({"complete": False}))
    _write_csv(tmp_path / "ok.csv", [_lab("openmantra", 0, "white", "w")])
    with pytest.raises(ValueError, match="not a complete run"):
        bc.correct(run, tmp_path / "ok.csv", n_boot=10)


def test_correct_line_art_per_dataset_and_area_weighted(tmp_path):
    # line_art tiles: Manga109's are really white (small boxes), OpenMantra's really line art (big boxes)
    regions = ([_reg("manga109", i, "white") for i in range(8)] + [_reg("manga109", 8, "line_art", 10), _reg("manga109", 9, "line_art", 10)]
               + [_reg("openmantra", 10 + i, "white") for i in range(8)]
               + [_reg("openmantra", 18, "line_art", 300), _reg("openmantra", 19, "line_art", 300)])
    run = _run_dir(tmp_path, regions)
    labels = [_lab("manga109", 0, "white", "w"), _lab("openmantra", 10, "white", "w"),
              _lab("manga109", 8, "line_art", "w"), _lab("manga109", 9, "line_art", "w"),
              _lab("openmantra", 18, "line_art", "l"), _lab("openmantra", 19, "line_art", "l")]
    _write_csv(tmp_path / "labels.csv", labels)
    out = bc.correct(run, tmp_path / "labels.csv", n_boot=50)
    m, o = out["datasets"]["manga109"], out["datasets"]["openmantra"]
    assert m["count"]["white"]["corrected"] == 1.0 and o["count"]["line_art"]["corrected"] == 0.2
    assert m["count_pooled"]["white"]["corrected"] == 0.9  # pooled: half the line_art tiles were white
    ag = out["agreement_by_dataset"]["manga109"]["line_art"]
    assert (ag["k"], ag["n"]) == (0, 2)
    pooled = bc.correct(run, tmp_path / "labels.csv", n_boot=50, per_dataset=())
    assert pooled["datasets"]["manga109"]["count"]["white"]["corrected"] == 0.9
    # area weighting: pooled line_art tiles are 20 px of white vs 600 px of line art
    a = pooled["datasets"]["manga109"]["area"]
    assert a["line_art"]["corrected"] == pytest.approx(20 * (600 / 620) / 820, abs=1e-4)


def test_precision_floor_moves_only_its_own_bucket():
    tot = {"white": 900, "line_art": 100}
    hand = [("white", "white")] * 25 + [("line_art", "white")] * 5 + [("line_art", "line_art")] * 5
    lo = bc.wilson(25, 25)[0]
    assert bc.precision_floor(tot, hand, "white", lo) == pytest.approx((900 * lo + 50) / 1000)
    assert bc.precision_floor(tot, hand, "line_art", 0.2) == pytest.approx(100 * 0.2 / 1000)


def test_run_fails_fast_on_bad_region_settings(roots, tmp_path):
    out = tmp_path / "run"
    for bad in ({"margin_px": -1}, {"interior": False, "margin_px": 0}):
        cfg = _cfg(roots, out)
        cfg["region"].update(bad)
        with pytest.raises(ValueError):
            bc.run(cfg, det=_Both(), log=lambda *a: None)
        assert not out.exists()
    cfg = _cfg(roots, out)
    cfg["classifier"] = {"tone_fracc": 0.5}
    with pytest.raises(ValueError, match="tone_fracc"):
        bc.run(cfg, det=_Both(), log=lambda *a: None)
    assert not out.exists()


def test_summary_counts_all_pages_and_pages_with_regions(roots, tmp_path):
    res = bc.run(_cfg(roots, tmp_path / "run"), det=_Both(), log=lambda *a: None)
    s = res["summary"]["openmantra"]
    assert s["n_pages"] == 2 and s["n_pages_with_regions"] == 2
    m = res["summary"]["manga109"]
    assert m["n_pages"] == len(bc.list_pages(_cfg(roots, tmp_path / "x"), "manga109")) >= m["n_pages_with_regions"]


def test_cached_detector_key_and_device(tmp_path):
    w = tmp_path / "w.pt"
    w.write_bytes(b"weights")
    a = bc.CachedDetector({"weights": str(w), "mask_level": 127, "device": "cpu"}, tmp_path / "c")
    b = bc.CachedDetector({"weights": str(w), "mask_level": 200, "device": "cpu"}, tmp_path / "c")
    c = bc.CachedDetector({"weights": str(w), "mask_level": 127, "device": "cuda"}, tmp_path / "c")
    assert len({a.dir, b.dir, c.dir}) == 3
    # an older cache file without a device field counts as the key's device
    page = bc.PageRef("openmantra", "b", 0, "", ())
    path = a._path(page)
    path.parent.mkdir(parents=True)
    np.savez_compressed(path, blocks=np.zeros((0, 4), np.int32), mask=np.packbits(np.zeros((4, 9), bool), axis=1),
                        shape=np.array([4, 9]))
    a(page, np.zeros((4, 9, 3), np.uint8))
    assert a.device == "cpu" and a.hits == 1


def test_sheet_and_score_guards(tmp_path):
    from src.data.background_check import _write_sheet, score
    with pytest.raises(ValueError, match="no regions"):
        _write_sheet(tmp_path / "s", [], [])
    _write_csv(tmp_path / "count_labels.csv", [{**_lab("manga109", 0, "white", "w"), "x0": 0, "y0": 0, "x1": 9, "y1": 9,
                                               "features": "{}"}])
    with pytest.raises(ValueError, match="train-crop"):
        score(tmp_path / "count_labels.csv", recompute=True, manga109_root=str(tmp_path))


def test_make_from_count_blind_sheet(roots, tmp_path, monkeypatch):
    from src.data.background_check import make_from_count
    run = tmp_path / "run"
    bc.run(_cfg(roots, run), det=_Both(), log=lambda *a: None)
    monkeypatch.setattr(bc, "CachedDetector", lambda dcfg, cache_dir: _Both())
    make_from_count(run, tmp_path / "check", n_per_label=2, seed=0, blind=True)
    assert (tmp_path / "check" / "sheet.jpg").is_file()
    with open(tmp_path / "check" / "labels.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(run / "per_region.csv", newline="", encoding="utf-8") as f:
        avail = Counter(r["label"] for r in csv.DictReader(f) if r["label"] in LABELS)
    assert len(rows) == sum(min(2, n) for n in avail.values())
    assert all(r["true"] == "" and r["pred"] in LABELS and r["dataset"] in bc.DATASETS for r in rows)


def test_make_from_count_excludes_reviewed_pages(roots, tmp_path, monkeypatch):
    from src.data.background_check import make_from_count
    run = tmp_path / "run"
    bc.run(_cfg(roots, run), det=_Both(), log=lambda *a: None)
    seen = tmp_path / "seen"
    bc.run({**_cfg(roots, seen), "datasets": ["openmantra"]}, det=_Both(), log=lambda *a: None)
    monkeypatch.setattr(bc, "CachedDetector", lambda dcfg, cache_dir: _Both())
    make_from_count(run, tmp_path / "check", n_per_label=4, seed=0, blind=True, exclude_runs=[seen])
    with open(tmp_path / "check" / "labels.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows and all(r["dataset"] == "manga109" for r in rows)
