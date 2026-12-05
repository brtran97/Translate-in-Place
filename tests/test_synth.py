"""CPU tests for the synthetic text-removal generator (src/data/synth/).

Tests that render Japanese text need the Noto CJK JP fonts (python scripts/download_models.py)
and skip without them. The end-to-end test runs on a generated mock Manga109, detector off.
"""

import hashlib
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.data.synth.bubble import draw_bubble, make_bubble
from src.data.synth.degrade import make_input, touched_blocks
from src.data.synth.io import load_sample, sample_dirs
from src.data.synth.text_render import (Cell, TextStyle, break_columns, font_cmap, normalize, render_block,
                                        tokenize, usable)
from src.eval.image_metrics import eval_region

REPO = Path(__file__).resolve().parents[1]
FONT = REPO / "data" / "fonts" / "NotoSansCJKjp-Regular.otf"
needs_font = pytest.mark.skipif(not FONT.is_file(), reason="Noto CJK JP font missing; run scripts/download_models.py")


# ------------------------------------------------------------------ text

def test_normalize():
    assert normalize("各隊・・・・") == "各隊…"
    assert normalize("え......") == "え……"
    assert normalize("はい!") == "はい！"
    assert normalize("なに!?") == "なに!?"
    assert normalize("あ い　う") == "あいう"


def test_tokenize_vertical_forms_rotation_pairs():
    cells = tokenize("「うーむ」、っ!?12…")
    assert cells[0] == Cell("﹁", "upright")
    assert cells[2] == Cell("ー", "rotate")
    assert cells[4] == Cell("﹂", "upright") and cells[5] == Cell("︑", "upright")
    assert cells[6] == Cell("っ", "small")
    assert cells[7] == Cell("!?", "pair") and cells[8] == Cell("12", "pair")
    assert cells[9] == Cell("︙", "upright")
    # horizontal text keeps the ordinary forms, one full-width digit or mark per cell
    assert [c.text for c in tokenize("「うー」", vertical=False)] == ["「", "う", "ー", "」"]
    assert [c.text for c in tokenize("1と12と123!?", vertical=False)] == \
        ["１", "と", "１", "２", "と", "１", "２", "３", "！", "？"]
    # 3+ digits become full-width, one per cell; odd !/? runs end in a full-width mark
    assert [c.text for c in tokenize("123")] == ["１", "２", "３"]
    assert [c.text for c in tokenize("!!!")] == ["!!", "！"]


def test_break_columns_balanced_and_kinsoku():
    cells = tokenize("あいうえおかきくけ")
    cols = break_columns(cells, 4)
    assert [len(c) for c in cols] == [3, 3, 3]
    cols = break_columns(tokenize("あいう、えお"), 3)
    assert cols[0][-1].text == "︑"  # the comma hangs instead of starting a column
    assert all(c[0].text not in "︑︒" for c in cols)


@needs_font
def test_usable_filters():
    cm = font_cmap(str(FONT))
    assert usable("うーむ！", cm)
    assert not usable("……", cm)          # punctuation only
    assert not usable("OKだよ", cm)       # Latin letters
    assert not usable("あ", cm)           # too short
    assert not usable("あ" * 40, cm)      # too long
    assert not usable("ーー", cm)          # long marks aren't kana
    assert not usable("・・ー", cm)


@needs_font
@pytest.mark.parametrize("vertical", [True, False])
@pytest.mark.parametrize("stroke", [None, 255])
def test_render_block(vertical, stroke):
    st = TextStyle(str(FONT), 30, 0, stroke, 3 if stroke is not None else 0, vertical, 4, rotation=5.0)
    rgba, info = render_block("進捗状況はどーなって", st)
    assert rgba.dtype == np.uint8 and rgba.shape[2] == 4
    a = rgba[..., 3]
    assert a.any() and a[0].any() and a[-1].any() and a[:, 0].any() and a[:, -1].any()  # cropped to ink
    assert info["n_lines"] == 3 and info["cells"] == 10
    if stroke is not None:  # the outline colour shows up
        assert (rgba[..., 0][a == 255] == 255).any()


# ------------------------------------------------------------------ bubble

def test_bubble_fits_and_interior_polygon():
    rng = np.random.default_rng(0)
    cfg = {"font_px": 30, "tail_p": 1.0, "box_p": 0.5}
    made = 0
    for _ in range(20):
        b = make_bubble((512, 512), (100, 220), rng, cfg)
        if b is None:
            continue
        made += 1
        assert b.coverage.shape == (512, 512)
        assert (b.interior <= b.coverage + 1e-6).all()
        assert not b.coverage[:4].any() and not b.coverage[:, -4:].any()  # inside the crop
        img = draw_bubble(np.full((512, 512, 3), 128, np.uint8), b)
        cx, cy = map(int, b.center)
        assert (img[cy, cx] == 255).all()
        poly = np.array(b.interior_polygon)
        assert poly.ndim == 2 and poly.shape[1] == 2 and len(poly) >= 4
        assert b.meta()["shape"] in ("ellipse", "box")
    assert made >= 10


def test_narration_boxes_have_no_tail():
    rng = np.random.default_rng(3)
    shapes = []
    for _ in range(40):
        b = make_bubble((512, 512), (80, 160), rng, {"font_px": 30, "tail_p": 1.0, "box_p": 0.5})
        if b is not None:
            shapes.append((b.shape, b.tail is not None))
    assert ("box", True) not in shapes and ("box", False) in shapes and ("ellipse", True) in shapes


def test_bubble_too_big_returns_none():
    assert make_bubble((256, 256), (300, 300), np.random.default_rng(0), {"font_px": 30}) is None


# ------------------------------------------------------------------ degradation

def _layer(h=40, w=24):
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[5:-5, 8:16, 3] = 255  # a black bar
    return rgba


@pytest.mark.parametrize("sigma,quality", [(0.0, None), (0.8, None), (0.0, 75), (1.0, 80)])
def test_input_matches_target_outside_text_blocks_and_E(sigma, quality):
    rng = np.random.default_rng(1)
    target = rng.integers(0, 256, (128, 128, 3)).astype(np.uint8)  # busy texture: worst case for JPEG
    rgba = _layer()
    x, y = 50, 30
    mask_pixel = np.zeros((128, 128), bool)
    mask_pixel[y:y + 40, x:x + 24] = rgba[..., 3] > 0
    mask_box = np.zeros_like(mask_pixel)
    mask_box[y + 1:y + 39, x + 4:x + 20] = True
    E = eval_region(mask_pixel, mask_box)
    inp = make_input(target, rgba, (x, y), E, sigma, quality)
    assert (inp[~E] == target[~E]).all()
    from src.data.synth.degrade import blur_layer, place_layer
    _, alpha = blur_layer(*place_layer(rgba, (x, y), (128, 128)), sigma)
    untouched = ~touched_blocks(alpha)
    assert (inp[untouched] == target[untouched]).all()
    assert (inp[mask_pixel] < 40).mean() > 0.5  # the text is there


def test_make_input_deterministic():
    target = np.full((64, 64, 3), 200, np.uint8)
    E = np.ones((64, 64), bool)
    a = make_input(target, _layer(), (10, 10), E, 0.7, 80)
    b = make_input(target, _layer(), (10, 10), E, 0.7, 80)
    assert np.array_equal(a, b)


def test_touched_blocks_alignment():
    a = np.zeros((20, 20), np.float32)
    a[9, 9] = 1
    t = touched_blocks(a)
    assert t[8:16, 8:16].all() and t.sum() == 64


# ------------------------------------------------------------------ end to end on mock Manga109

def _gen_cfg(mock_root: Path, out_root: Path) -> dict:
    from src.data.synth.generate import load_config
    cfg = load_config(REPO / "configs" / "data" / "synth_test.yaml")
    cfg.update(manga109_root=str(mock_root), out_root=str(out_root))
    cfg["types"] = {"white_bubble": 2, "screentone": 2, "line_art": 2, "dark_fill": 1}
    cfg["filters"]["detector"]["enabled"] = False
    cfg["filters"]["min_ink_frac"] = 0.005
    cfg["census"]["capacity_frac"] = 1.0
    cfg["title_cap_factor"] = 10
    cfg["fonts"] = [{"path": str(FONT), "p": 1.0}]
    return cfg


def _digest(root: Path) -> str:
    h = hashlib.sha256()
    for d in sample_dirs(root):
        for f in sorted(d.iterdir()):
            h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()


@pytest.fixture(scope="module")
def mock_root(tmp_path_factory):
    from src.data.mock_manga109 import generate
    root = tmp_path_factory.mktemp("manga109_mock")
    generate(root, n_books=10, n_pages=6, seed=0)
    return root


@needs_font
def test_generate_end_to_end(mock_root, tmp_path):
    from src.data.synth.generate import run
    cfg = _gen_cfg(mock_root, tmp_path / "a")
    rec = run(cfg, log=lambda *a: None)
    root = Path(cfg["out_root"])
    dirs = sample_dirs(root)
    assert len(dirs) == sum(rec["made"].values()) > 0
    assert not [p for p in root.iterdir() if p.name.startswith(".tmp-")]
    test_titles = set(rec["titles"])
    for d in dirs:
        s = load_sample(d)
        assert s.input.shape == (512, 512, 3)
        assert s.meta["book"] in test_titles and s.meta["split"] == "test"
        E = eval_region(s.mask_pixel, s.mask_box, cfg["eval_dilate_px"])
        assert (s.input[~E] == s.target[~E]).all()
        if s.background == "white_bubble":
            assert s.meta["bubble"]["interior_polygon"]
    for f in ("config.yaml", "census.json", "manifest.csv"):
        assert (root / f).is_file()
    saved = yaml.safe_load((root / "config.yaml").read_text())
    assert all(len(f["sha256"]) == 64 for f in saved["fonts"])
    assert saved["complete"] is True

    # same seed -> byte-identical samples
    cfg2 = _gen_cfg(mock_root, tmp_path / "b")
    run(cfg2, log=lambda *a: None)
    assert _digest(root) == _digest(Path(cfg2["out_root"]))

    # refuses to write into a non-empty root without overwrite
    with pytest.raises(FileExistsError):
        run(_gen_cfg(mock_root, tmp_path / "a"), log=lambda *a: None)

    # the evaluator accepts the samples (exact outside-E check)
    from src.experiments.inpainting.run_eval import run as run_eval
    ecfg = yaml.safe_load((REPO / "configs" / "inpainting" / "telea.yaml").read_text())
    ecfg["data"]["root"] = str(root)
    ecfg["metrics"]["lpips_pretrained"] = False
    ecfg["device"] = "cpu"
    summary = run_eval(ecfg, tmp_path / "eval")
    assert summary["n_samples"] == len(dirs)


def test_quotas_water_fill():
    from src.data.synth.generate import compute_quotas
    census = {
        "A": [{"page": p, "types": ["white_bubble", "dark_fill"]} for p in range(10)],
        "B": [{"page": p, "types": ["white_bubble"]} for p in range(10)],
        "C": [{"page": 0, "types": ["white_bubble", "dark_fill"]}],
    }
    cfg = {"title_cap_factor": 2.0, "max_crops_per_page": 2, "census": {"capacity_frac": 0.5}}
    q = compute_quotas(census, {"white_bubble": 9, "dark_fill": 6}, cfg)
    # dark_fill is scarcer, so it picks first each round and takes C's single page
    assert {t: q[t]["dark_fill"] for t in q} == {"A": 4, "B": 0, "C": 1}  # A: 2x the even share
    assert {t: q[t]["white_bubble"] for t in q} == {"A": 5, "B": 4, "C": 0}
    # no title gets more samples than its pages can supply
    assert all(sum(q[t].values()) <= {"A": 10, "B": 10, "C": 1}[t] for t in q)


def test_quotas_share_scarce_pages_evenly():
    from src.data.synth.generate import compute_quotas
    # 6 pages with room for one crop each, all hosting both types: the 6 crops split 3/3
    census = {"A": [{"page": p, "page_room": 1, "types": ["white_bubble", "dark_fill"]} for p in range(6)]}
    cfg = {"title_cap_factor": 2.0, "max_crops_per_page": 3, "census": {"capacity_frac": 1.0}}
    q = compute_quotas(census, {"white_bubble": 10, "dark_fill": 10}, cfg)
    assert q["A"] == {"white_bubble": 3, "dark_fill": 3}


def test_free_windows_avoid_occupied_and_spine():
    from src.data.synth.generate import free_windows
    occ = np.zeros((600, 1200), np.uint8)
    occ[:, 100:110] = 255
    wins = free_windows(occ, 512)
    assert len(wins)
    for x, y in wins:
        assert not occ[y:y + 512, x:x + 512].any()
        assert x + 512 <= 600 or x >= 600


def test_crosses_frame():
    from src.data.synth.generate import crosses_frame
    frames = [(0, 0, 100, 100), (110, 0, 200, 100)]
    assert not crosses_frame((10, 10, 50, 50), frames)        # inside one panel
    assert crosses_frame((80, 10, 120, 50), frames)           # straddles the gutter
    assert not crosses_frame((101, 10, 109, 50), frames)      # in the gutter, touches neither
    assert not crosses_frame((10, 10, 50, 50), [])
    assert crosses_frame((60, 10, 80, 50), [(0, 0, 100, 100), (50, 0, 200, 100)])  # overlap of slanted panels


def test_page_detector_rejects_raw_mask_text():
    from src.data.synth.generate import PageDetector

    class Fake:
        def detect_with_raw(self, img):
            raw = np.zeros(img.shape[:2], np.uint8)
            raw[0:20, 0:20] = 255  # 400 px of unboxed text in the top-left corner
            return [], raw, raw

    det = PageDetector.__new__(PageDetector)
    det.min_overlap, det.max_mask_px, det.mask_level, det.model, det.cache = 64, 300, 127, Fake(), {}
    img = np.zeros((100, 103, 3), np.uint8)
    assert det.mask_px("b", 0, img, (0, 0, 50, 50)) == 400
    assert not det.clear("b", 0, img, (0, 0, 50, 50))
    assert det.clear("b", 0, img, (50, 50, 100, 100))


def test_contact_sheet_refuses_too_tall(tmp_path):
    from src.data.synth.sheet import contact_sheet
    from src.data.synth.io import save_sample, Sample
    img = np.full((64, 64, 3), 255, np.uint8)
    m = np.zeros((64, 64), bool)
    m[10:20, 10:20] = True
    for i in range(3):
        save_sample(tmp_path, Sample(f"s{i}", img, img, m, m, {"background": "line_art"}))
    with pytest.raises(ValueError):
        contact_sheet(tmp_path, tmp_path / "x.jpg", size=30000)
    assert contact_sheet(tmp_path, tmp_path / "ok.jpg", size=64).is_file()


@needs_font
def test_failed_setup_leaves_out_root_untouched(mock_root, tmp_path):
    from src.data.synth.generate import run
    cfg = _gen_cfg(mock_root, tmp_path / "a")
    run(cfg, log=lambda *a: None)
    before = sorted(p.name for p in (tmp_path / "a").iterdir())
    bad = _gen_cfg(mock_root, tmp_path / "a")
    bad["filters"]["detector"] = {"enabled": True, "weights": str(tmp_path / "missing.pt")}
    with pytest.raises(FileNotFoundError):
        run(bad, overwrite=True, log=lambda *a: None)
    assert sorted(p.name for p in (tmp_path / "a").iterdir()) == before


@needs_font
def test_classifier_typo_fails_before_out_root_is_touched(mock_root, tmp_path):
    from src.data.synth.generate import run
    run(_gen_cfg(mock_root, tmp_path / "a"), log=lambda *a: None)
    before = sorted(p.name for p in (tmp_path / "a").iterdir())
    bad = _gen_cfg(mock_root, tmp_path / "a")
    bad["classifier"] = {"tone_fraq": 0.5}
    with pytest.raises(ValueError, match="tone_fraq"):
        run(bad, overwrite=True, log=lambda *a: None)
    assert sorted(p.name for p in (tmp_path / "a").iterdir()) == before


def test_disjoint_count_cap():
    from src.data.synth.generate import disjoint_count
    wins = np.array([(x, y) for y in (0, 512) for x in (0, 512, 1024)])  # 6 disjoint windows
    assert disjoint_count(wins, 512) == 4
    assert disjoint_count(wins, 512, cap=6) == 6
    assert disjoint_count(wins, 512, cap=2) == 2
