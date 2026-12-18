"""CPU tests for the real-page figure (src/experiments/inpainting/real_grid.py): the selection rule on
hand-made rows, and select -> build end to end on the mock real-page runs of test_residual_text.py."""

import csv
import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from src.experiments.inpainting import background_count as bc
from src.experiments.inpainting import real_grid as rg
from src.experiments.inpainting import real_pages as rpg
from src.experiments.inpainting.qual_grid import HOLE_RGB
from tests.test_residual_text import StubDetector, _rp, _run, roots  # noqa: F401  (roots is a fixture)

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- the rule on hand-made rows

def _row(lin, lout):
    return {"letters_in": str(lin), "letters_out": str(lout)}


def _regions(spec):
    """spec: {(book, page, rid, mask): (letters_in, out_a, out_b, out_c)} -> per-run region dicts."""
    out = {"a": {}, "b": {}, "c": {}}
    for (book, page, rid, mask), (lin, *outs) in spec.items():
        k = ("openmantra", book, str(page), str(rid), mask)
        for run, o in zip(out, outs):
            out[run][k] = _row(lin, o)
    return out


def test_gap_ranking_ties_and_integer_ids():
    regions = _regions({
        ("bk", 10, 1, "pixel"): (5, 0, 4, 0),    # gap 4, letters_in 5
        ("bk", 2, 1, "pixel"): (5, 0, 4, 0),     # same gap and letters_in: page 2 before page 10 (integers)
        ("bk", 3, 1, "pixel"): (9, 0, 4, 0),     # same gap, more letters_in: first
        ("bk", 4, 1, "pixel"): (9, 0, 9, 0),     # largest gap
        ("bk", 5, 1, "pixel"): (9, 0, 0, 0),     # gap 0: never a gap row
        ("bk", 6, 2, "pixel"): (9, 0, 0, 3),     # negative gap
        ("bk", 7, 10, "pixel"): (5, 0, 3, 0),    # same page, gap and letters_in: region 2 before 10
        ("bk", 7, 2, "pixel"): (5, 0, 3, 0),
    })
    rows = rg.select_rows(regions, ("b", "c"), "openmantra", ["pixel"], top=10, random_n=0, seed=0)
    assert [r.key[2] for r in rows] == ["4", "3", "2", "10", "7"]
    assert rows[-1].key[3] == "2"  # one region per page: region 10 of page 7 is skipped
    assert all(r.reason == "gap" for r in rows)
    # the pair is named, not taken from the run order
    rows_ab = rg.select_rows(regions, ("c", "b"), "openmantra", ["pixel"], top=10, random_n=0, seed=0)
    assert [r.key[2] for r in rows_ab] == ["6"]
    with pytest.raises(ValueError, match="--gap"):
        rg.select_rows(regions, ("b", "x"), "openmantra", ["pixel"], 1, 0, 0)


def test_one_region_per_page_across_masks_and_random_rows():
    regions = _regions({
        ("bk", 1, 1, "pixel"): (9, 0, 8, 0),
        ("bk", 1, 2, "pixel"): (9, 0, 7, 0),     # same page as the first: skipped
        ("bk", 2, 1, "pixel"): (9, 0, 6, 0),
        ("bk", 1, 1, "box"): (9, 0, 9, 0),       # page 1 already taken by the pixel rows: skipped
        ("bk", 3, 1, "box"): (9, 0, 5, 0),
        ("bk", 4, 1, "pixel"): (0, 0, 0, 0),     # letters_in 0: never drawn
        ("bk", 5, 1, "pixel"): (3, 0, 0, 0),
        ("bk", 6, 1, "pixel"): (3, 0, 0, 0),
        ("bk", 5, 1, "box"): (3, 0, 0, 0),
        ("bk", 7, 1, "box"): (3, 0, 0, 0),
    })
    rows = rg.select_rows(regions, ("b", "c"), "openmantra", ["pixel", "box"], top=2, random_n=1, seed=0)
    pages = [r.page for r in rows]
    assert len(pages) == len(set(pages)) == 5
    gap = [(r.mask, r.key[2], r.key[3]) for r in rows if r.reason == "gap"]
    assert gap == [("pixel", "1", "1"), ("pixel", "2", "1"), ("box", "3", "1")]
    rand = [r for r in rows if r.reason == "random"]
    assert [r.mask for r in rand] == ["pixel", "box"]
    assert all(r.key[2] in {"5", "6", "7"} for r in rand)
    again = rg.select_rows(regions, ("b", "c"), "openmantra", ["pixel", "box"], top=2, random_n=1, seed=0)
    assert [r.key for r in again] == [r.key for r in rows]  # seeded
    order = rg.display_order(rows, ["pixel", "box"])
    assert [(r.mask, r.reason) for r in order] == [("pixel", "gap"), ("pixel", "gap"), ("pixel", "random"),
                                                   ("box", "gap"), ("box", "random")]
    asym = rg.asymmetry(regions, ("b", "c"), "openmantra", ["pixel"])["pixel"]
    assert asym == {"c_fewer": 3, "b_fewer": 0, "equal": 3, "regions": 6}


# ---------------------------------------------------------------- select -> build on mock runs

@pytest.fixture
def mock(roots, tmp_path):  # noqa: F811
    rp = _rp(roots, tmp_path)
    a, ids = _run(rp, tmp_path, "telea", name="big_lama_real")
    _run(rp, tmp_path, "white_fill", name="c3_real")
    _run(rp, tmp_path, "telea", name="c4_real")
    _write_stub_cache(rp, ids)
    Path(rp["page_list"]).write_text(rpg.list_text(ids))
    cfg = tmp_path / "real_pages.yaml"
    cfg.write_text(yaml.safe_dump(rp))
    runs = [str(tmp_path / n) for n in ("big_lama_real", "c3_real", "c4_real")]
    return {"tmp": tmp_path, "cfg": str(cfg), "runs": runs, "out": str(tmp_path / "figs"), "rp": rp}


def _write_stub_cache(rp, ids):
    """StubDetector caches nothing (tag "stub"): write its text masks in CachedDetector's format, where
    real_grid looks for the detector cache of a run."""
    det = StubDetector(rp)
    for ref in rpg.resolve(rp, ids):
        blocks, text, _ = det.full(ref, bc.load_image(ref.image_path))
        path = Path(rp["cache_dir"]) / "detector" / "stub" / ref.dataset / ref.book / f"{ref.index:04d}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, blocks=np.array(blocks, np.int32).reshape(-1, 4), mask=np.packbits(text, axis=1),
                            shape=np.array(text.shape), device=np.array("cpu"))


def _cache_path(m, row):
    return Path(m["rp"]["cache_dir"]) / "detector" / "stub" / row["dataset"] / row["book"] / f"{row['page']:04d}.npz"


def _select(m, *extra):
    argv = ["select", "--config", m["cfg"], "--runs", *m["runs"], "--out-dir", m["out"], "--name", "t", *extra]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # tmp_path is outside git: allowed, with a warning
        return rg.cmd_select(rg.build_parser().parse_args(argv), argv)


def _build(m, *extra):
    argv = ["build", "--out-dir", m["out"], "--name", "t", "--tile", "64", *extra]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rg.cmd_build(rg.build_parser().parse_args(argv), argv)


def test_select_then_build(mock):
    paths = _select(mock, "--top", "1", "--random", "1")
    sel = json.loads(paths["selection"].read_text())
    assert sel["rows"] and sel["gap"] == ["c3_real", "c4_real"]
    assert {r["name"] for r in sel["runs"]} == {"big_lama_real", "c3_real", "c4_real"}
    needed = paths["needed"].read_text().splitlines()
    assert needed == sorted(set(needed))
    # exactly what build reads: every run's regions.jsonl, each chosen page's PNG per run and mask, and the
    # detector cache file of each non-box row's page
    runs = [rpg.RealRun(p) for p in mock["runs"]]
    rows = [rg.Row(r["reason"], rg._row_key(r)) for r in sel["rows"]]
    expect = {str(Path(p) / "outputs" / "regions.jsonl") for p in mock["runs"]}
    expect |= {str(rg.output_png(r, row.key)) for r in runs for row in rows}
    expect |= {str(_cache_path(mock, r)) for r in sel["rows"] if r["inference_mask"] != "box"}
    assert any(p.endswith(".npz") for p in expect)
    assert set(needed) == expect and all(Path(p).is_file() for p in needed)
    assert all(r["detector_cache_tag"] == "stub" for r in sel["runs"])

    out = _build(mock)
    img = Image.open(out["png"])
    assert img.width > 4 * 64 and img.height > len(rows) * 64
    side = json.loads(out["sidecar"].read_text())
    assert side["credit"].startswith("Pages from OpenMantra") and len(side["rows"]) == len(rows)
    assert all("crop_yyxx" in r for r in side["rows"])
    text = out["sidecar"].read_text()
    ocr = [json.loads(ln) for ln in (Path(mock["runs"][0]) / "outputs" / "regions.jsonl").read_text().splitlines()]
    assert "text_in" not in text and "text_out" not in text
    assert not any(j["text_in"] and j["text_in"] in text for j in ocr)  # no OCR strings anywhere


def test_build_refuses_missing_files_box_mismatch_and_drift(mock):
    paths = _select(mock, "--top", "1", "--random", "1")
    sel = json.loads(paths["selection"].read_text())
    needed = paths["needed"].read_text().splitlines()
    png = next(p for p in needed if p.endswith(".png"))
    data = Path(png).read_bytes()
    Path(png).unlink()
    with pytest.raises(FileNotFoundError, match="needed files missing"):
        _build(mock)
    Path(png).write_bytes(data)

    # boxes must agree across runs
    jl = Path(mock["runs"][2]) / "outputs" / "regions.jsonl"
    orig = jl.read_text()
    k = rg._row_key(sel["rows"][0])
    lines = []
    for ln in orig.splitlines():
        j = json.loads(ln)
        if (j["dataset"], j["book"], str(j["page"]), str(j["region_id"]), j["inference_mask"]) == k:
            j["box"] = [v + 1 for v in j["box"]]
        lines.append(json.dumps(j, ensure_ascii=False))
    jl.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match=r"box \[.*\] in c4_real but"):
        _build(mock)
    jl.write_text(orig)

    # per_region.csv changed after select
    pr = Path(mock["runs"][1]) / "per_region.csv"
    orig = pr.read_text()
    with open(pr, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if (r["dataset"], r["book"], r["page"], r["region_id"], r["inference_mask"]) == k:
            r["letters_out"] = str(int(r["letters_out"]) + 1)
    with open(pr, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(ValueError, match="rerun select"):
        _build(mock)
    pr.write_text(orig)
    _build(mock)  # restored: builds again


def test_frozen_page_list_and_debug(mock):
    Path(mock["rp"]["page_list"]).write_text("dataset,book,page\nopenmantra,book,0\n")
    with pytest.raises(ValueError, match="frozen page list"):
        _select(mock)
    paths = _select(mock, "--debug")  # debug runs needn't be on the frozen list; 1 gap + 1 random per mask
    sel = json.loads(paths["selection"].read_text())
    assert sel["debug"] is True and sel["top"] == 1 and sel["random"] == 1
    _build(mock)


def test_masks_must_be_distinct_and_present(mock):
    for bad in ("pixel,pixel", ","):
        with pytest.raises(ValueError, match="--masks"):
            _select(mock, "--masks", bad)


def test_tracked_output_path_is_refused(mock):
    argv = ["select", "--config", mock["cfg"], "--runs", *mock["runs"], "--out-dir", str(REPO / "docs"),
            "--name", "never_written"]
    with pytest.raises(PermissionError):
        rg.cmd_select(rg.build_parser().parse_args(argv), argv)
    assert not list((REPO / "docs").glob("never_written*"))
    tracked = REPO / "docs"  # build checks its output paths before reading anything
    argv = ["build", "--out-dir", str(tracked), "--name", "t"]
    with pytest.raises(PermissionError):
        rg.cmd_build(rg.build_parser().parse_args(argv), argv)
    assert not list(tracked.glob("t.*"))


# ---------------------------------------------------------------- the rebuilt hole and its drawing

def test_mask_labels():
    assert rg.mask_label("pixel") == "tight mask"
    assert rg.mask_label("pixel_dil5") == "dilated 5 px"
    assert rg.mask_label("pixel_dil2") == "dilated 2 px"
    assert rg.mask_label("box") == "box mask"
    with pytest.raises(ValueError):
        rg.mask_label("dilated")


def test_hole_matches_hole_px_and_bad_cache_fails(mock):
    runs = [rpg.RealRun(p) for p in mock["runs"]]
    keys = sorted(runs[0].regions)  # every region of every page and mask, both datasets
    regs = rg.page_regions(runs, keys)
    for k in keys:  # rebuild_hole checks per_page and per_region hole_px itself
        ref = rpg.resolve(mock["rp"], [{"dataset": k[0], "book": k[1], "page": int(k[2])}])[0]
        hole = rg.rebuild_hole(mock["rp"], runs[0], k, regs[k[:3] + (k[4],)],
                               bc.load_image(ref.image_path).shape[:2])
        assert int(hole.sum()) == int(runs[0].pages[k[:3] + (k[4],)]["hole_px"]) > 0
    assert {k[4] for k in keys} == {"pixel", "pixel_dil2", "box"} and {k[0] for k in keys} == set(rpg.DATASETS)

    paths = _select(mock, "--masks", "pixel_dil2,pixel", "--top", "1", "--random", "1")
    sel = json.loads(paths["selection"].read_text())
    _build(mock)

    pix = next(r for r in sel["rows"] if r["inference_mask"] != "box")
    cache = _cache_path(mock, pix)
    orig = cache.read_bytes()
    with np.load(cache) as z:
        h, w = (int(v) for v in z["shape"])
        blocks = z["blocks"]
    # an empty text mask of the right size: the hole no longer matches hole_px
    np.savez_compressed(cache, blocks=blocks, mask=np.packbits(np.zeros((h, w), bool), axis=1),
                        shape=np.array([h, w]), device=np.array("cpu"))
    with pytest.raises(ValueError, match="rebuilt hole has"):
        _build(mock)
    # a mask of the wrong size
    np.savez_compressed(cache, blocks=blocks, mask=np.packbits(np.zeros((h + 1, w), bool), axis=1),
                        shape=np.array([h + 1, w]), device=np.array("cpu"))
    with pytest.raises(ValueError, match="cached mask is"):
        _build(mock)
    cache.write_bytes(orig)
    _build(mock)


def test_box_mismatch_on_a_non_scored_region_fails(mock):
    paths = _select(mock, "--top", "1", "--random", "1")
    sel = json.loads(paths["selection"].read_text())
    runs = [rpg.RealRun(p) for p in mock["runs"]]
    keys = [rg._row_key(r) for r in sel["rows"]]
    regs = rg.page_regions(runs, keys)
    k = next(k for k in keys if len(regs[k[:3] + (k[4],)]) > 1)  # a page with another region
    other = next(rid for rid in regs[k[:3] + (k[4],)] if rid != k[3])
    jl = Path(mock["runs"][1]) / "outputs" / "regions.jsonl"
    orig = jl.read_text()
    lines = []
    for ln in orig.splitlines():
        j = json.loads(ln)
        if (j["dataset"], j["book"], str(j["page"]), str(j["region_id"]), j["inference_mask"]) == k[:3] + (other, k[4]):
            j["box"] = [v + 1 for v in j["box"]]
        lines.append(json.dumps(j, ensure_ascii=False))
    jl.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match=rf"region {other} box .* in c3_real but"):
        _build(mock)
    jl.write_text(orig)


def test_box_only_needs_no_cache(mock):
    paths = _select(mock, "--masks", "box", "--top", "1", "--random", "1")
    needed = paths["needed"].read_text().splitlines()
    assert needed and not any(p.endswith(".npz") for p in needed)
    cache = Path(mock["rp"]["cache_dir"]) / "detector" / "stub"
    cache.rename(cache.with_name("stub_moved"))  # build must not read it
    try:
        _build(mock)
    finally:
        cache.with_name("stub_moved").rename(cache)


def test_box_row_shows_red_hole_and_blue_scored_box():
    img = np.full((300, 300, 3), 255, np.uint8)
    box = [80, 60, 200, 230]
    hole = np.zeros((300, 300), bool)
    hole[box[1]:box[3], box[0]:box[2]] = True  # box row: the hole is the box
    yyxx = rg.crop_for(box, (300, 300), 32)
    red_only = rg.outlined(img, hole, yyxx, 64)
    both = rg._scored_box(red_only, box, yyxx, 64)
    is_red = lambda t: (t == np.array(HOLE_RGB)).all(-1)  # noqa: E731
    is_blue = (both == np.array(rg.SCORED_RGB)).all(-1)
    assert is_red(red_only).any() and is_blue.any()
    assert (is_red(both) == is_red(red_only)).all()  # the blue box never covers the red ring


def test_cache_folder_comes_from_the_config(mock):
    """The cache folder follows the real-page config in use (like the page images), not the path the run
    recorded; the run's detector_cache_tag still picks the cache."""
    old = Path(mock["rp"]["cache_dir"])
    new = old.with_name("cache_moved")
    old.rename(new)
    try:
        rp = dict(mock["rp"], cache_dir=str(new))
        Path(mock["cfg"]).write_text(yaml.safe_dump(rp))
        paths = _select(mock, "--masks", "pixel", "--top", "1", "--random", "1")
        npz = [p for p in paths["needed"].read_text().splitlines() if p.endswith(".npz")]
        assert npz and all(p.startswith(str(new / "detector" / "stub")) for p in npz)
        _build(mock)
    finally:
        new.rename(old)
        Path(mock["cfg"]).write_text(yaml.safe_dump(mock["rp"]))
