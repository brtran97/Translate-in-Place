"""Tests for the qualitative-grid script (src/experiments/inpainting/qual_grid.py). CPU only, tiny fake runs."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

import src.experiments.inpainting.qual_grid as qg
from src.data.synth.io import Sample, save_sample
from src.eval.image_metrics import composite, eval_region
from src.experiments.inpainting.run_eval import CSV_FIELDS, inference_mask

MASKS = ["pixel", "pixel_dil5", "box"]
S = 64
CAVEAT = "Training data undocumented. It may include Manga109."


def _sample(sid: str, bg: str, box: tuple[int, int, int, int], book: str, page: int, seed: int) -> Sample:
    rng = np.random.default_rng(seed)
    target = rng.integers(150, 256, (S, S, 3), dtype=np.uint8)
    y0, y1, x0, x1 = box
    mask_box = np.zeros((S, S), bool)
    mask_box[y0:y1, x0:x1] = True
    mask_pixel = np.zeros((S, S), bool)
    mask_pixel[y0 + 1:y1 - 1:2, x0 + 1:x1 - 1] = True  # stripes inside the box
    inp = target.copy()
    inp[mask_pixel] = 0
    return Sample(sid, inp, target, mask_pixel, mask_box, {"background": bg, "book": book, "page": page})


# s1 has a tall, narrow text block (40 x 8) at the right edge: the crop must stay square and inside.
SAMPLES = [
    _sample("s0", "white_bubble", (20, 36, 18, 40), "BookA", 3, 0),
    _sample("s1", "screentone", (2, 42, 54, 62), "BookB", 7, 1),
    _sample("s2", "line_art", (24, 40, 10, 30), "BookA", 9, 2),
]
# lpips per (run, sample); every mask gets the same value plus a small mask offset.
LPIPS = {"a": {"s0": 0.1, "s1": 0.3, "s2": 0.2}, "b": {"s0": 0.2, "s1": 0.1, "s2": 0.2}}
MASK_OFFSET = {"pixel": 0.0, "pixel_dil5": 0.01, "box": 0.02}


@pytest.fixture
def data_root(tmp_path) -> Path:
    root = tmp_path / "data"
    for s in SAMPLES:
        save_sample(root, s)
    return root


def _fake_run(tmp_path: Path, data_root: Path, name: str, values: dict[str, float], fill: int, *,
              caveat: str | None = None, exact: tuple[str, str] | None = None, summary: bool = True,
              samples: list[Sample] = SAMPLES) -> Path:
    d = tmp_path / "runs" / name
    d.mkdir(parents=True)
    rec = {"name": name, "sha256": None if caveat is None else "abc123", **({"caveat": caveat} if caveat else {})}
    cfg = {"run_name": name, "data": {"root": str(data_root)}, "inference_masks": MASKS,
           "metrics": {"eval_dilate_px": 5}, "inpainter_record": rec}
    (d / "config.yaml").write_text(yaml.safe_dump(cfg))
    with open(d / "per_sample.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for s in samples:
            region = eval_region(s.mask_pixel, s.mask_box, 5)
            for m in MASKS:
                hole = inference_mask(s, m)
                out = composite(np.full_like(s.input, fill), s.input, hole)
                (d / "outputs" / m).mkdir(parents=True, exist_ok=True)
                Image.fromarray(out).save(d / "outputs" / m / f"{s.sample_id}.png")
                lp = values[s.sample_id] + MASK_OFFSET[m]
                mse = 0.0 if exact == (s.sample_id, m) else 100 * lp
                w.writerow({"sample_id": s.sample_id, "book": s.meta["book"], "page": s.meta["page"],
                            "background": s.background, "inference_mask": m, "eval_px": int(region.sum()),
                            "hole_px": int(hole.sum()), "mae": 10 * lp, "mse": mse,
                            "psnr": "" if mse == 0 else 10 * math.log10(255 ** 2 / mse),
                            "ssim": 1 - lp, "lpips": lp, "pred_outside_maxdiff": 0, "seconds": 0.01})
    if summary:
        (d / "summary.json").write_text(json.dumps({"run_name": name, "inpainter": rec}))
    return d


@pytest.fixture
def runs(tmp_path, data_root) -> list[Path]:
    return [_fake_run(tmp_path, data_root, "a", LPIPS["a"], 255),
            _fake_run(tmp_path, data_root, "b", LPIPS["b"], 0, caveat=CAVEAT, exact=("s2", "box"))]


@pytest.fixture
def repo(tmp_path) -> Path:
    """A git repo whose ign/ folder is ignored."""
    r = tmp_path / "repo"
    r.mkdir()
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    (r / ".gitignore").write_text("ign/\n")
    (r / "ign").mkdir()
    return r


def _setup(paths):
    loaded = qg.load_runs(paths)
    by = {r.name: r for r in loaded}
    return loaded, by, qg.sample_info(loaded), set(MASKS)


def _sel(paths, **kw):
    loaded, by, info, masks = _setup(paths)
    for k in ("sort",):
        if isinstance(kw.get(k), str):
            kw[k] = qg.parse_key(kw[k], by, masks)
    if "where" in kw:
        kw["where"] = [qg.parse_where(w, by, masks) for w in kw["where"]]
    return qg.select(info, by, **kw)


# --------------------------------------------------------------------------- loading


def test_blank_psnr_is_inf_for_exact_fill(runs):
    b = qg.load_run(runs[1])
    assert b.rows[("s2", "box")]["psnr"] == math.inf
    assert math.isfinite(b.rows[("s2", "pixel")]["psnr"])


def test_other_blank_metric_errors(runs):
    p = runs[0] / "per_sample.csv"
    rows = list(csv.DictReader(open(p)))
    rows[0]["lpips"] = ""
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(ValueError, match="has no lpips"):
        qg.load_run(runs[0])


def test_missing_summary_is_incomplete(tmp_path, data_root):
    d = _fake_run(tmp_path, data_root, "c", LPIPS["a"], 255, summary=False)
    with pytest.raises(FileNotFoundError, match="incomplete run"):
        qg.load_run(d)


def test_rows_must_agree_between_runs(tmp_path, runs):
    p = runs[1] / "per_sample.csv"
    rows = list(csv.DictReader(open(p)))
    rows[0]["hole_px"] = "1"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(ValueError, match="hole_px"):
        qg.load_runs(runs)
    with open(p, "w", newline="") as f:  # b drops a whole sample: complete on its own, but not paired with a
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(r for r in rows if r["sample_id"] != "s0")
    with pytest.raises(ValueError, match="different .sample, mask. rows"):
        qg.load_runs(runs)


def test_every_sample_needs_every_mask(runs):
    for d in runs:  # both runs lose the same row, so they still agree with each other
        p = d / "per_sample.csv"
        rows = [r for r in csv.DictReader(open(p)) if not (r["sample_id"] == "s1" and r["inference_mask"] == "box")]
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writeheader()
            w.writerows(rows)
    with pytest.raises(ValueError, match="every sample x inference mask"):
        qg.load_runs(runs)


def test_data_root_compared_as_paths(runs, data_root):
    cfg = yaml.safe_load((runs[1] / "config.yaml").read_text())
    cfg["data"]["root"] = str(data_root) + "/"
    (runs[1] / "config.yaml").write_text(yaml.safe_dump(cfg))
    assert qg.resolve_data_root(qg.load_runs(runs), None) == data_root


def test_duplicate_run_names_refused(runs):
    with pytest.raises(ValueError, match="unique"):
        qg.load_runs([runs[0], runs[0]])


# --------------------------------------------------------------------------- keys and selection


def test_ids_keep_order_unknown_errors(runs):
    assert _sel(runs, ids=["s2", "s0"]).ids == ["s2", "s0"]
    with pytest.raises(ValueError, match="unknown sample ids: zz"):
        _sel(runs, ids=["s0", "zz"])


def test_ids_reordered_by_sort(runs):
    assert _sel(runs, ids=["s0", "s1", "s2"], sort="a:box:lpips").ids == ["s1", "s2", "s0"]


def test_background_filter(runs):
    assert _sel(runs, backgrounds=["screentone", "line_art"], random_n=10).ids == ["s1", "s2"]
    with pytest.raises(ValueError, match="unknown background"):
        _sel(runs, backgrounds=["sky"])


def test_where_single_gap_and_negative_threshold(runs):
    assert _sel(runs, where=["a:pixel:lpips>0.15"], sort="a:pixel:lpips").ids == ["s1", "s2"]
    # gap a - b on lpips: s0 -0.1, s1 +0.2, s2 0
    assert _sel(runs, where=["a:pixel:lpips-b:pixel:lpips<-0.05"], sort="a:pixel:lpips").ids == ["s0"]
    assert _sel(runs, where=["a:pixel:lpips-b:pixel:lpips>=0"], sort="a:pixel:lpips").ids == ["s1", "s2"]


def test_sort_worst_and_best_on_key_and_gap(runs):
    assert _sel(runs, sort="a:box:lpips").ids == ["s1", "s2", "s0"]  # lpips: worst = highest
    assert _sel(runs, sort="a:box:lpips", order="best").ids == ["s0", "s2", "s1"]
    assert _sel(runs, sort="a:box:ssim").ids == ["s1", "s2", "s0"]  # ssim: worst = lowest
    assert _sel(runs, sort="a:box:lpips-b:box:lpips", top=1).ids == ["s1"]
    assert _sel(runs, sort="a:box:lpips-b:box:lpips", order="best", top=1).ids == ["s0"]


def test_gap_metrics_must_match(runs):
    with pytest.raises(ValueError, match="same metric"):
        _sel(runs, sort="a:box:lpips-b:box:mae")


def test_unknown_run_mask_metric(runs):
    for bad, msg in [("zz:box:lpips", "unknown run"), ("a:nope:lpips", "unknown inference mask"),
                     ("a:box:fid", "bad key")]:
        with pytest.raises(ValueError, match=msg):
            _sel(runs, sort=bad)


def test_gap_with_hyphenated_run_names(tmp_path, data_root):
    paths = [_fake_run(tmp_path, data_root, "c3-box", LPIPS["a"], 255),
             _fake_run(tmp_path, data_root, "c4-pix", LPIPS["b"], 0)]
    loaded, by, info, masks = _setup(paths)
    k = qg.parse_key("c3-box:box:lpips-c4-pix:box:lpips", by, masks)
    assert (k.a.run, k.b.run) == ("c3-box", "c4-pix")
    assert k.value(by, "s1") == pytest.approx(0.2)
    key, op, v = qg.parse_where("c3-box:box:lpips-c4-pix:box:lpips<-0.05", by, masks)
    assert (op, v) == ("<", -0.05)


def test_inf_minus_inf_is_zero(tmp_path, data_root):
    paths = [_fake_run(tmp_path, data_root, "x", LPIPS["a"], 255, exact=("s0", "box")),
             _fake_run(tmp_path, data_root, "y", LPIPS["a"], 255, exact=("s0", "box"))]
    loaded, by, info, masks = _setup(paths)
    assert qg.parse_key("x:box:psnr-y:box:psnr", by, masks).value(by, "s0") == 0.0


def test_per_background_random_and_sorted(runs):
    r = _sel(runs, per_background=1)
    assert sorted(r.ids) == ["s0", "s1", "s2"]  # one per type present
    assert _sel(runs, per_background=1).ids == r.ids  # seeded: stable
    assert _sel(runs, per_background=5, sort="a:box:lpips").ids == ["s0", "s1", "s2"]  # BACKGROUNDS order


def test_per_background_truncates_within_a_type(tmp_path):
    extra = [*SAMPLES, _sample("s3", "white_bubble", (10, 30, 10, 30), "BookC", 1, 3),
             _sample("s4", "white_bubble", (30, 50, 30, 50), "BookC", 2, 4)]
    root = tmp_path / "data4"
    for s in extra:
        save_sample(root, s)
    vals = {**LPIPS["a"], "s3": 0.5, "s4": 0.05}  # white_bubble lpips: s0 0.1, s3 0.5, s4 0.05
    paths = [_fake_run(tmp_path, root, "a", vals, 255, samples=extra)]
    # sorted worst first: the worst white bubble (s3), then the only screentone and line_art samples
    assert _sel(paths, per_background=1, sort="a:box:lpips").ids == ["s3", "s1", "s2"]
    assert _sel(paths, per_background=2, sort="a:box:lpips", order="best").ids == ["s4", "s0", "s1", "s2"]
    r = _sel(paths, per_background=1, seed=5)
    assert len(r.ids) == 3 and r.ids[0] in {"s0", "s3", "s4"} and r.ids[1:] == ["s1", "s2"]
    assert _sel(paths, per_background=1, seed=5).ids == r.ids
    picks = {_sel(paths, per_background=1, seed=k).ids[0] for k in range(20)}
    assert len(picks) > 1  # the white_bubble pick really is random across seeds


def test_random_is_seeded(runs):
    a = _sel(runs, random_n=2, seed=3).ids
    assert len(a) == 2 and _sel(runs, random_n=2, seed=3).ids == a


def test_defaults(runs, monkeypatch):
    monkeypatch.setattr(qg, "DEFAULT_RANDOM", 2)
    assert len(_sel(runs).ids) == 2  # no flags: random DEFAULT_RANDOM
    assert _sel(runs, sort="a:box:lpips").ids == ["s1", "s2", "s0"]  # sorted: everything that matches


def test_count_flag_rules(runs):
    with pytest.raises(ValueError, match="--top needs --sort"):
        _sel(runs, top=2)
    with pytest.raises(ValueError, match="at most one"):
        _sel(runs, sort="a:box:lpips", top=1, random_n=1)
    with pytest.raises(ValueError, match="--order needs --sort"):
        _sel(runs, order="best")


def test_empty_match_names_the_filter(runs):
    with pytest.raises(ValueError, match=r"no samples left after a:box:lpips > 5 \(3 before it\)"):
        _sel(runs, where=["a:box:lpips>5"])


# --------------------------------------------------------------------------- tiles and layout


def test_square_crop_clamped_at_edge():
    s = SAMPLES[1]
    region = eval_region(s.mask_pixel, s.mask_box, 5)
    y0, y1, x0, x1 = qg.square_crop(region, 4)
    assert y1 - y0 == x1 - x0  # square
    assert 0 <= y0 and y1 <= S and 0 <= x0 and x1 <= S
    ys, xs = np.nonzero(region)
    assert y0 <= ys.min() and ys.max() < y1 and x0 <= xs.min() and xs.max() < x1  # contains E
    assert qg.square_crop(region, 100) == (0, S, 0, S)  # capped at the image


def test_fmt_value():
    assert qg.fmt_value("psnr", math.inf) == "∞"
    assert qg.fmt_value("lpips", -0.0123) == "−0.012"
    assert qg.first_sentence(CAVEAT) == "Training data undocumented."


def test_grid_layout_and_checks(runs, data_root):
    loaded = qg.load_runs(runs)
    grid = qg.build_grid(loaded, data_root, ["s1", "s2"], MASKS, ["lpips", "psnr"], tile_px=32, font_size=10)
    font = qg.ImageFont.truetype(str(qg.font_path()), 10)
    n = max(len(qg.score_lines(r.rows[(sid, m)], ["lpips", "psnr"], font, 32))
            for r in loaded for sid in ("s1", "s2") for m in MASKS)
    assert n == 2  # two metrics don't fit on one line of a 32 px tile: wrapped, not cut off
    g = qg.layout(32, 2, MASKS, font, n)
    footer = qg._wrap(f"* b: {qg.first_sentence(CAVEAT)}", font, g.text_width)
    assert grid.image.size == (g.width, qg.figure_height(g, 2, 3, 0, len(footer)))
    assert g.width == 2 * g.margin + g.strip + 4 * (32 + g.gap)  # input, target, 2 runs
    rec = {r["sample_id"]: r for r in grid.samples}
    assert rec["s2"]["scores"]["b"]["box"]["psnr"] is None  # inf -> null in JSON
    for r in grid.samples:  # one square crop per sample
        y0, y1, x0, x1 = r["crop_yyxx"]
        assert y1 - y0 == x1 - x0
    # no caveat -> no footer
    no_cav = qg.build_grid(loaded[:1], data_root, ["s1"], ["box"], ["lpips"], tile_px=32, font_size=10)
    g1 = qg.layout(32, 1, ["box"], font, 1)
    assert no_cav.image.size[1] == qg.figure_height(g1, 1, 1, 0, 0)


def test_missing_output_png(runs, data_root):
    (runs[0] / "outputs" / "box" / "s1.png").unlink()
    with pytest.raises(FileNotFoundError, match="save_outputs"):
        qg.build_grid(qg.load_runs(runs), data_root, ["s1"], MASKS, ["lpips"], tile_px=32)


def test_output_changed_outside_hole(runs, data_root):
    p = runs[1] / "outputs" / "pixel" / "s0.png"
    a = np.array(Image.open(p))
    a[0, 0] = 255 - a[0, 0]
    Image.fromarray(a).save(p)
    with pytest.raises(ValueError, match="differ outside the region"):
        qg.build_grid(qg.load_runs(runs), data_root, ["s0"], MASKS, ["lpips"], tile_px=32)


def test_wrong_data_root_caught(runs, tmp_path):
    other = tmp_path / "other"
    s = SAMPLES[0]
    bigger = s.mask_box.copy()
    bigger[10:12, 10:12] = True
    save_sample(other, Sample(s.sample_id, s.input, s.target, s.mask_pixel, bigger, s.meta))
    with pytest.raises(ValueError, match="eval_px"):
        qg.build_grid(qg.load_runs(runs), other, ["s0"], ["box"], ["lpips"], tile_px=32)


def test_pad_and_tile_validated(runs, data_root):
    loaded = qg.load_runs(runs)
    with pytest.raises(ValueError, match="--pad must be >= 0"):
        qg.build_grid(loaded, data_root, ["s0"], ["box"], ["lpips"], pad=-1, tile_px=32)
    with pytest.raises(ValueError, match="--tile must be >= 32"):
        qg.build_grid(loaded, data_root, ["s0"], ["box"], ["lpips"], tile_px=0)


def test_scores_wrap_between_metrics(runs, data_root):
    loaded = qg.load_runs(runs)
    font = qg.ImageFont.truetype(str(qg.font_path()), 10)
    row = loaded[0].rows[("s0", "box")]
    lines = qg.score_lines(row, list(qg.METRICS), font, 64)
    assert len(lines) > 1 and all(font.getlength(ln) <= 64 for ln in lines)
    assert all(ln.split()[0] in qg.METRIC_NAMES.values() for ln in lines)  # each line starts with a metric
    assert qg.score_lines(row, ["lpips"], font, 256) == ["LPIPS 0.120"]
    grid = qg.build_grid(loaded, data_root, ["s0"], ["box"], list(qg.METRICS), tile_px=64, font_size=10)
    n = max(len(qg.score_lines(r.rows[("s0", "box")], list(qg.METRICS), font, 64)) for r in loaded)
    g = qg.layout(64, 2, ["box"], font, n)
    footer = qg._wrap(f"* b: {qg.first_sentence(CAVEAT)}", font, g.text_width)
    assert grid.image.size == (g.width, qg.figure_height(g, 1, 1, 0, len(footer)))


def test_too_tall_refused(runs, data_root, monkeypatch):
    monkeypatch.setattr(qg, "MAX_HEIGHT", 100)
    with pytest.raises(ValueError, match="px tall"):
        qg.build_grid(qg.load_runs(runs), data_root, ["s0", "s1"], MASKS, ["lpips"], tile_px=32)


# --------------------------------------------------------------------------- output guard


def test_guard_ignored_tracked_outside(repo, tmp_path):
    assert qg.check_output_path(repo / "ign" / "x.png") is True
    assert qg.check_output_path(repo / "ign" / "new" / "deeper" / "x.png") is True  # parent not there yet
    with pytest.raises(PermissionError, match="not gitignored"):
        qg.check_output_path(repo / "fig.png")
    outside = tmp_path / "plain"
    outside.mkdir()
    with pytest.warns(UserWarning, match="outside any git repository"):
        assert qg.check_output_path(outside / "x.png") is False


def test_guard_ignores_locale(tmp_path, monkeypatch):
    monkeypatch.setenv("LANG", "de_DE.UTF-8")
    monkeypatch.setenv("LC_ALL", "de_DE.UTF-8")
    outside = tmp_path / "plain"
    outside.mkdir()
    with pytest.warns(UserWarning, match="outside any git repository"):
        assert qg.check_output_path(outside / "x.png") is False


def test_guard_fails_closed(repo, monkeypatch):
    real = subprocess.run

    def fake(cmd, *a, **kw):
        if "check-ignore" in cmd:
            return subprocess.CompletedProcess(cmd, 128, "", "fatal: something")
        return real(cmd, *a, **kw)

    monkeypatch.setattr(qg.subprocess, "run", fake)
    with pytest.raises(RuntimeError, match="exit 128"):
        qg.check_output_path(repo / "ign" / "x.png")


# --------------------------------------------------------------------------- CLI end to end


def test_main_writes_png_and_sidecar(runs, repo, capsys):
    out = repo / "ign" / "figs" / "g.png"
    qg.main(["--runs", *map(str, runs), "--out", str(out), "--sort", "a:box:lpips-b:box:lpips", "--top", "2",
             "--tile", "32", "--metrics", "psnr,lpips"])
    assert out.is_file()
    side = json.loads(out.with_suffix(".json").read_text())
    assert [s["sample_id"] for s in side["samples"]] == ["s1", "s2"]
    assert side["titles"] == ["BookA", "BookB"]
    assert side["selection"] == "sorted worst first by a:box:lpips-b:box:lpips; first 2"
    assert {r["name"]: r["sha256"] for r in side["runs"]} == {"a": None, "b": "abc123"}
    assert side["runs"][1]["caveat"] == CAVEAT
    assert "git_commit" in side and side["eval_dilate_px"] == 5
    assert "--top" in side["argv"]


def test_main_refuses_when_only_the_png_is_ignored(runs, repo):
    (repo / ".gitignore").write_text("*.png\n")
    out = repo / "fig.png"
    with pytest.raises(PermissionError, match="fig.json"):
        qg.main(["--runs", *map(str, runs), "--out", str(out), "--tile", "32"])
    assert not out.exists() and not out.with_suffix(".json").exists()


def test_blank_book_page(runs, repo):
    for d in runs:
        p = d / "per_sample.csv"
        rows = list(csv.DictReader(open(p)))
        for r in rows:
            r["book"] = r["page"] = ""
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writeheader()
            w.writerows(rows)
    out = repo / "ign" / "nobook.png"
    qg.main(["--runs", *map(str, runs), "--out", str(out), "--tile", "32", "--ids", "s0"])
    assert json.loads(out.with_suffix(".json").read_text())["titles"] == []


def test_main_refuses_tracked_path_before_writing(runs, repo):
    out = repo / "fig.png"
    with pytest.raises(PermissionError):
        qg.main(["--runs", *map(str, runs), "--out", str(out), "--tile", "32"])
    assert not out.exists() and not out.with_suffix(".json").exists()
