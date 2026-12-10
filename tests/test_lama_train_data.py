"""CPU tests for the stage 2 training data: mask samplers (masks.py), dataset and stream sampler
(data.py), mask_stats, the generator's variants_per_window, and the split configs.

The dataset tests use small hand-made samples (no fonts, no Manga109). The generator tests run on
a mock Manga109 and need the Noto CJK JP font (skipped without it).
"""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml
from torch.utils.data import DataLoader

from src.data.synth.io import Sample, load_sample, sample_dirs, save_sample
from src.experiments.inpainting.lama_train.data import (StreamSampler, SynthTrainSet, advance_cursor, check_complete,
                                                        epoch_order, val_keys)
from src.experiments.inpainting.lama_train.masks import (MaskConfig, bubble_region, c3_mask, c4_mask, draw_dilation,
                                                         open_region, sample_masks)
from src.pipeline.masks import dilate

REPO = Path(__file__).resolve().parents[1]
FONT = REPO / "data" / "fonts" / "NotoSansCJKjp-Regular.otf"
needs_font = pytest.mark.skipif(not FONT.is_file(), reason="Noto CJK JP font missing; run scripts/download_models.py")
S = 512


def _ellipse_poly(cx, cy, a, b, n=64):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + a * np.cos(t), cy + b * np.sin(t)], 1).round().astype(int).tolist()


def _text_mask(rng, x, y, cols=3, rows=6, cell=18):
    """A text-like pixel mask: a few columns of small blobs."""
    m = np.zeros((S, S), np.uint8)
    for c in range(cols):
        for r in range(rows):
            cv2.rectangle(m, (x + c * cell * 2, y + r * cell), (x + c * cell * 2 + cell - 6, y + r * cell + cell - 6), 1, 2)
    return m.astype(bool)


def _make_split(root: Path, n: int = 6, complete: bool | None = True) -> Path:
    rng = np.random.default_rng(0)
    for i in range(n):
        target = rng.integers(0, 256, (S, S, 3), dtype=np.uint8)
        bubble = i % 2 == 0
        mp = _text_mask(rng, 200, 150)
        meta = {"background": "white_bubble" if bubble else ["screentone", "line_art", "dark_fill"][i % 3],
                "book": "Mock", "page": i}
        if bubble:
            poly = _ellipse_poly(240, 210, 110, 150)
            region = bubble_region(poly, (S, S), 0)
            target[region] = 255
            meta["bubble"] = {"interior_polygon": poly}
        inp = target.copy()
        inp[mp] = 0
        ys, xs = np.nonzero(mp)
        box = np.zeros((S, S), bool)
        box[ys.min() - 4:ys.max() + 5, xs.min() - 4:xs.max() + 5] = True
        save_sample(root, Sample(f"Mock_{i:03d}_00", inp, target, mp, box, meta))
    if complete is not None:
        (root / "config.yaml").write_text(yaml.safe_dump({"complete": complete}))
    return root


# ------------------------------------------------------------------ masks

def test_mask_config_roundtrip_and_unknown_key():
    cfg = MaskConfig()
    assert MaskConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))) == cfg
    with pytest.raises(ValueError, match="unknown"):
        MaskConfig.from_dict({"dilate": 3})


def test_c4_mask_is_eval_dilation():
    m = _text_mask(None, 100, 100)
    assert (c4_mask(m, 0) == m).all()
    for d in (1, 5, 8):
        assert (c4_mask(m, d) == (dilate(m.astype(np.uint8) * 255, d) > 0)).all()


def test_dilation_range_and_sharing():
    cfg = MaskConfig()
    ds = {draw_dilation(0, e, i, cfg) for e in range(3) for i in range(200)}
    assert ds == set(range(cfg.dilate_px[0], cfg.dilate_px[1] + 1))
    m = _text_mask(None, 100, 100)
    meta = {"background": "line_art"}
    for i in range(10):
        _, i3 = sample_masks(m, meta, 0, 1, i, "c3")
        m4, i4 = sample_masks(m, meta, 0, 1, i, "c4")
        assert i3["dilation"] == i4["dilation"] and i3["c4_area"] == i4["area"] == int(m4.sum())


def test_masks_deterministic_and_epoch_dependent():
    m = _text_mask(None, 100, 100)
    meta = {"background": "screentone"}
    a, _ = sample_masks(m, meta, 7, 2, 5, "c3")
    b, _ = sample_masks(m, meta, 7, 2, 5, "c3")
    assert (a == b).all()
    others = [sample_masks(m, meta, 7, e, 5, "c3")[0] for e in range(3, 6)]
    assert any((o != a).any() for o in others)
    assert a.dtype == bool and a.any()


@pytest.mark.parametrize("target", [250, 800, 4000, 20000, 65000])
def test_c3_area_within_tol_open_crop(target):
    cfg = MaskConfig()
    region = open_region((S, S), cfg.edge_margin_px)
    for k in range(12):
        m, info = c3_mask((S, S), target, np.random.default_rng([target, k]), region, cfg)
        assert m.any() and not (m & ~region).any()
        assert info["within_tol"] and not info["capped"], info
        assert abs(int(m.sum()) / target - 1) <= cfg.area_tol + 1e-9
    kinds = {c3_mask((S, S), target, np.random.default_rng([target, k, 1]), region, cfg)[1]["kind"] for k in range(20)}
    assert kinds == {"strokes", "boxes"}


@pytest.mark.parametrize("fill", [0.3, 0.6, 0.85])
def test_c3_inside_small_bubble(fill):
    cfg = MaskConfig()
    poly = _ellipse_poly(256, 256, 30, 45)  # ~4,200 px, like the smallest test-split bubble
    region = bubble_region(poly, (S, S), cfg.bubble_erode_px)
    target = int(fill * region.sum())
    for k in range(10):
        m, info = c3_mask((S, S), target, np.random.default_rng([k]), region, cfg)
        assert not (m & ~region).any()
        assert info["within_tol"] and not info["capped"], info


def test_c3_capped_when_target_exceeds_region():
    cfg = MaskConfig()
    region = bubble_region(_ellipse_poly(256, 256, 40, 40), (S, S), cfg.bubble_erode_px)
    m, info = c3_mask((S, S), int(1.3 * region.sum()), np.random.default_rng(0), region, cfg)
    assert info["capped"] and info["goal"] == int(cfg.region_cap * region.sum())
    assert m.sum() <= (1 + cfg.area_tol) * info["goal"]


def test_bubble_region_erosion_removes_rim():
    poly = _ellipse_poly(256, 256, 60, 80)
    full, eroded = bubble_region(poly, (S, S), 0), bubble_region(poly, (S, S), 2)
    assert (eroded <= full).all() and eroded.sum() < full.sum()
    # no eroded pixel within 2 px of the outside
    outside = ~full
    near = dilate(outside.astype(np.uint8) * 255, 2) > 0
    assert not (eroded & near).any()


def test_white_bubble_without_polygon_raises():
    with pytest.raises(ValueError, match="interior_polygon"):
        sample_masks(_text_mask(None, 100, 100), {"background": "white_bubble"}, 0, 0, 0, "c3")


# ------------------------------------------------------------------ stream sampler

def test_epoch_order_is_seeded_permutation():
    a = epoch_order(50, 0, 0)
    assert sorted(a.tolist()) == list(range(50))
    assert (a == epoch_order(50, 0, 0)).all() and (a != epoch_order(50, 0, 1)).any()
    assert (a != epoch_order(50, 1, 0)).any()


def _take(it, k):
    return [next(it) for _ in range(k)]


@pytest.mark.parametrize("consumed", [0, 3, 7, 9, 20])
def test_stream_resume_matches_uninterrupted(consumed):
    n = 7
    full = _take(iter(StreamSampler(n, 3)), 40)
    cur = advance_cursor(0, 0, consumed, n)
    resumed = _take(iter(StreamSampler(n, 3, start=cur)), 40 - consumed)
    assert resumed == full[consumed:]
    assert full[:n] == [(0, int(i)) for i in epoch_order(n, 3, 0)]


def test_advance_cursor():
    assert advance_cursor(0, 0, 9, 7) == (1, 2)
    assert advance_cursor(2, 5, 2, 7) == (3, 0)
    with pytest.raises(ValueError):
        advance_cursor(0, 7, 1, 7)


# ------------------------------------------------------------------ dataset

def test_dataset_items(tmp_path):
    root = _make_split(tmp_path / "split")
    c3, c4 = SynthTrainSet(root, "c3", seed=0), SynthTrainSet(root, "c4", seed=0)
    assert len(c3) == 6
    s = load_sample(sample_dirs(root)[1])
    x3, x4 = c3[(0, 1)], c4[(0, 1)]
    assert torch.equal(x3["input"], x3["target"])
    assert torch.equal(x4["input"], torch.from_numpy(s.input.transpose(2, 0, 1).copy()).float() / 255)
    assert torch.equal(x3["target"], x4["target"])
    assert x3["mask"].shape == (1, S, S) and set(x3["mask"].unique().tolist()) <= {0.0, 1.0}
    assert x4["area_ratio"] == 1.0 and isinstance(x3["area_ratio"], float)
    assert x3["dilation"] == x4["dilation"] and x3["c4_area"] == x4["area"]
    with pytest.raises(TypeError, match=r"\(epoch, idx\)"):
        c3[1]


def test_dataset_refuses_incomplete_split(tmp_path):
    root = _make_split(tmp_path / "split", n=2, complete=False)
    with pytest.raises(RuntimeError, match="unfinished"):
        SynthTrainSet(root, "c4", seed=0)
    check_complete(_make_split(tmp_path / "nocfg", n=1, complete=None))  # hand-made data without config.yaml


def _batches(ds, start, workers, k, bs=4):
    dl = DataLoader(ds, batch_size=bs, sampler=StreamSampler(len(ds), 0, start=start), num_workers=workers)
    it = iter(dl)
    out = [next(it) for _ in range(k)]
    del it
    return out


def test_loader_workers_and_cursor_after_prefetch(tmp_path):
    root = _make_split(tmp_path / "split")
    ds = SynthTrainSet(root, "c3", seed=0)
    b0 = _batches(ds, (0, 0), 0, 3)
    b2 = _batches(ds, (0, 0), 2, 3)
    for x, y in zip(b0, b2):
        assert torch.equal(x["mask"], y["mask"]) and torch.equal(x["input"], y["input"])
        assert torch.equal(x["area_ratio"], y["area_ratio"]) and x["area_ratio"].dtype == torch.float64
    # a loop that consumed 2 batches (prefetching workers ran ahead) saves advance_cursor(.., 2 * 4, n);
    # restarting there gives exactly the third batch (it crosses the epoch boundary: n = 6)
    cur = advance_cursor(0, 0, 2 * 4, len(ds))
    nxt = _batches(ds, cur, 2, 1)[0]
    assert nxt["sample_id"] == b2[2]["sample_id"] and torch.equal(nxt["mask"], b2[2]["mask"])
    assert (b2[2]["epoch"] == torch.tensor([1, 1, 1, 1])).all()


def test_val_keys(tmp_path):
    root = _make_split(tmp_path / "split", n=3)
    ds = SynthTrainSet(root, "c4", seed=0)
    assert [ds[k]["sample_id"] for k in val_keys(len(ds))] == [d.name for d in sample_dirs(root)]


def test_mask_stats_on_handmade_split(tmp_path):
    from src.experiments.inpainting.lama_train.mask_stats import collect, summarize
    root = _make_split(tmp_path / "split")
    rows = collect(root, 0, 2, MaskConfig())
    s = summarize(rows)
    assert s["groups"]["all"]["n"] == 12
    assert s["checks"]["bubble_c3_inside"]
    assert s["groups"]["white_bubble"]["c3_inside_eroded_interior"] == 1.0


# ------------------------------------------------------------------ generator variants and configs

def test_split_configs_differ_only_where_planned():
    def flat(d, pre=""):
        out = {}
        for k, v in d.items():
            out.update(flat(v, f"{pre}{k}.") if isinstance(v, dict) else {f"{pre}{k}": v})
        return out
    load = lambda s: flat(yaml.safe_load((REPO / "configs" / "data" / f"synth_{s}.yaml").read_text()))
    test, val, train = load("test"), load("val"), load("train")
    diff = lambda a, b: {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    assert diff(test, val) == {"split", "out_root"}
    allowed = {"split", "out_root", "variants_per_window"} | {f"types.{t}" for t in
                                                             ("white_bubble", "screentone", "line_art", "dark_fill")}
    assert diff(test, train) <= allowed and {"split", "variants_per_window"} <= diff(test, train)
    assert train["variants_per_window"] == 3 and val.get("variants_per_window", 1) == 1


@pytest.fixture(scope="module")
def mock_root(tmp_path_factory):
    from src.data.mock_manga109 import generate
    root = tmp_path_factory.mktemp("manga109_mock")
    generate(root, n_books=10, n_pages=6, seed=0)
    return root


def _gen_cfg(mock_root: Path, out_root: Path, k: int) -> dict:
    from src.data.synth.generate import load_config
    cfg = load_config(REPO / "configs" / "data" / "synth_test.yaml")
    cfg.update(manga109_root=str(mock_root), out_root=str(out_root), variants_per_window=k)
    cfg["types"] = {"white_bubble": 2, "screentone": 2, "line_art": 2, "dark_fill": 1}
    cfg["filters"]["detector"]["enabled"] = False
    cfg["filters"]["min_ink_frac"] = 0.005
    cfg["title_cap_factor"] = 10
    cfg["fonts"] = [{"path": str(FONT), "p": 1.0}]
    return cfg


@needs_font
def test_generator_variants(mock_root, tmp_path):
    from src.data.synth.generate import MANIFEST_FIELDS, run
    one = run(_gen_cfg(mock_root, tmp_path / "k1", 1), log=lambda *a: None)
    three = run(_gen_cfg(mock_root, tmp_path / "k3", 3), log=lambda *a: None)

    # K=1: no variant key or column, one sample per window
    with open(tmp_path / "k1" / "manifest.csv", newline="", encoding="utf-8") as f:
        assert tuple(csv.DictReader(f).fieldnames) == MANIFEST_FIELDS
    assert all("variant" not in load_sample(d).meta for d in sample_dirs(tmp_path / "k1"))
    assert one["made"] == one["made_windows"]

    # K=3: v0..v2 per window, sharing the crop; quotas, windows and shortfall in windows
    dirs = sample_dirs(tmp_path / "k3")
    groups = {}
    for d in dirs:
        m = load_sample(d).meta
        assert d.name.endswith(f"v{m['variant']}")
        groups.setdefault(d.name[:-2], set()).add((tuple(m["crop_xywh"]), m["background"], m["variant"]))
    for g in groups.values():
        assert len({c for c, _, _ in g}) == 1 and len({b for _, b, _ in g}) == 1
        assert 0 in {v for _, _, v in g}
    assert sum(three["made_windows"].values()) == len(groups)
    assert sum(three["made"].values()) == len(dirs) <= 3 * len(groups)
    totals = {"white_bubble": 2, "screentone": 2, "line_art": 2, "dark_fill": 1}
    assert three["shortfall"] == {bg: n - three["made_windows"].get(bg, 0) for bg, n in totals.items()
                                  if three["made_windows"].get(bg, 0) < n}
    with open(tmp_path / "k3" / "manifest.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows and all(r["variant"] in ("0", "1", "2") for r in rows)


# ------------------------------------------------------------------ review fixes (PR #22)

def test_stroke_drifts_one_way_per_stroke():
    """Upstream flips the angle per stroke: an even stroke goes left all the way, an odd one right."""
    from src.experiments.inpainting.lama_train.masks import stroke
    cfg = MaskConfig(segments=(5, 5), width_frac=(0.1, 0.1))
    for k in range(10):
        for idx, sign in ((0, -1), (1, 1)):
            m = stroke((S, S), 3000, (256, 256), np.random.default_rng(k), cfg, stroke_index=idx)
            xs = np.nonzero(m)[1]
            assert sign * (xs.mean() - 256) > 0, (k, idx, xs.mean())


def test_negative_keys_raise(tmp_path):
    from src.experiments.inpainting.lama_train.masks import mask_rng
    with pytest.raises(ValueError):
        mask_rng(-1, 0, 0, 0)
    with pytest.raises(ValueError):
        StreamSampler(5, 0, start=(-1, 0))
    with pytest.raises(ValueError):
        advance_cursor(-1, 0, 1, 5)
    ds = SynthTrainSet(_make_split(tmp_path / "split", n=2), "c4", seed=0)
    for key in ((0, -1), (-1, 0), (0, 2)):
        with pytest.raises(IndexError):
            ds[key]
    with pytest.raises(ValueError):
        SynthTrainSet(tmp_path / "split", "c4", seed=-1)


def test_mask_stats_checks_are_exact_and_fail_empty():
    from src.experiments.inpainting.lama_train.mask_stats import summarize
    def row(bg, within=True, inside=True):
        r = {"background": bg, "capped": False, "within": within, "ratio": 1.0, "c4_area": 100, "crop_px": S * S,
             "kind": "boxes", "primitives": 1}
        if bg == "white_bubble":
            r.update(c3_inside=inside, c4_leaves_interior=False)
        return r
    ok = [row("white_bubble") for _ in range(30000)] + [row("line_art")]
    assert all(summarize(ok)["checks"].values())
    leak = ok[:-2] + [row("white_bubble", inside=False), row("line_art")]  # 1 in 30,000: rounds to 1.0
    s = summarize(leak)
    assert s["groups"]["white_bubble"]["c3_inside_eroded_interior"] == 1.0 and not s["checks"]["bubble_c3_inside"]
    miss = [row("line_art", within=i >= 5) for i in range(100)]  # 95.0% passes, 94.0% fails
    assert summarize(miss)["checks"]["within_tol_per_type"]
    assert not summarize([row("line_art", within=i >= 6) for i in range(100)])["checks"]["within_tol_per_type"]
    assert not summarize([])["checks"]["nonempty"]


def test_mask_stats_cli_guards(tmp_path):
    from src.experiments.inpainting.lama_train.mask_stats import collect, main
    root = _make_split(tmp_path / "split", n=2)
    with pytest.raises(ValueError, match="epochs"):
        collect(root, 0, 0, MaskConfig())
    with pytest.raises(ValueError, match="limit"):
        collect(root, 0, 1, MaskConfig(), limit=0)
    # a contact sheet in a tracked repo path is refused before anything is written
    out = tmp_path / "stats"
    with pytest.raises(PermissionError):
        main(["--root", str(root), "--out", str(out), "--sheet", str(REPO / "docs" / "mask_sheet.jpg")])
    assert not out.exists() and not (REPO / "docs" / "mask_sheet.jpg").exists()
    # outside any repo the sheet is allowed (with a warning) and the run passes
    with pytest.warns(UserWarning):
        main(["--root", str(root), "--out", str(out), "--epochs", "1", "--sheet", str(tmp_path / "sheet.jpg")])
    assert (out / "summary.json").is_file() and (tmp_path / "sheet.jpg").is_file()


def test_variants_per_window_must_be_positive():
    from src.data.synth.generate import variants_per_window
    assert variants_per_window({}) == 1 and variants_per_window({"variants_per_window": 3}) == 3
    with pytest.raises(ValueError):
        variants_per_window({"variants_per_window": 0})


def test_mask_stats_debug_keeps_explicit_zero_limit(tmp_path):
    from src.experiments.inpainting.lama_train.mask_stats import main
    root = _make_split(tmp_path / "split", n=2)
    with pytest.raises(ValueError, match="limit"):
        main(["--root", str(root), "--debug", "--limit", "0", "--no-sheet", "--out", str(tmp_path / "o")])
