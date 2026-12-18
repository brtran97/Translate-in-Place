"""Tests for the post-hoc flatness split (src/experiments/inpainting/flatness.py). CPU only, tiny fake runs."""

from __future__ import annotations

import json
import shlex

import numpy as np
import pytest
import yaml

from src.data.synth.io import Sample, save_sample
from src.experiments.inpainting import flatness as fl
from tests.test_qual_grid import S, _fake_run


def _dark(sid: str, texture: int, seed: int) -> Sample:
    """A dark-fill sample whose clean target under the text is flat black (texture 0) or striped."""
    target = np.zeros((S, S, 3), np.uint8)
    if texture:
        target[::2] = texture  # stripes: std grows with `texture`
    mask_pixel = np.zeros((S, S), bool)
    mask_pixel[20:40, 20:40] = True
    mask_box = np.zeros((S, S), bool)
    mask_box[18:42, 18:42] = True
    inp = target.copy()
    inp[mask_pixel] = 255
    return Sample(sid, inp, target, mask_pixel, mask_box, {"background": "dark_fill", "book": "Bk", "page": seed})


# d0-d2 flat (A better), d3-d5 textured (B better); w0 is another background and must be ignored
SAMPLES = [_dark(f"d{i}", t, i) for i, t in enumerate((0, 0, 0, 60, 120, 200))]
SAMPLES.append(Sample("w0", np.full((S, S, 3), 255, np.uint8), np.full((S, S, 3), 255, np.uint8),
                      SAMPLES[0].mask_pixel, SAMPLES[0].mask_box, {"background": "white_bubble", "book": "Bk", "page": 9}))
A = {"d0": 0.1, "d1": 0.1, "d2": 0.1, "d3": 0.5, "d4": 0.5, "d5": 0.5, "w0": 0.0}
B = {"d0": 0.4, "d1": 0.4, "d2": 0.4, "d3": 0.2, "d4": 0.2, "d5": 0.2, "w0": 0.0}


@pytest.fixture
def runs(tmp_path):
    root = tmp_path / "data"
    for s in SAMPLES:
        save_sample(root, s)
    a = _fake_run(tmp_path, root, "a", A, 0, samples=SAMPLES)
    b = _fake_run(tmp_path, root, "b", B, 0, samples=SAMPLES)
    return [str(a), str(b)]


def test_flatness_is_grey_std_inside_hole():
    t = np.zeros((4, 4, 3), np.uint8)
    t[0] = 100
    hole = np.zeros((4, 4), bool)
    hole[:2] = True  # half 100, half 0
    assert fl.flatness(t, hole) == pytest.approx(50.0)
    with pytest.raises(ValueError):
        fl.flatness(t, np.zeros((4, 4), bool))


def test_split_counts_and_outputs(runs, tmp_path):
    out = tmp_path / "out"
    s = fl.run(runs, out, "dark_fill", "pixel", "lpips", flat_std=4.0)
    assert s["all"]["n"] == 6 and s["post_hoc"] is True  # the white bubble is filtered out
    assert s["near_uniform"]["n"] == 3 and s["near_uniform"]["a_wins"] == 3
    assert s["flattest_half"] == {"n": 3, "a_wins": 3, "b_wins": 0, "mean_a": pytest.approx(0.1), "mean_b": pytest.approx(0.4)}
    assert s["other_half"]["a_wins"] == 0 and s["other_half"]["b_wins"] == 3
    assert s["spearman_flatness_vs_gap"]["rho"] < -0.8  # flatter -> A further ahead
    assert json.loads((out / "summary.json").read_text())["a"] == "a"
    lines = (out / "per_sample.csv").read_text().splitlines()
    assert lines[0].split(",") == list(fl.FIELDS) and len(lines) == 7
    assert (out / "config.yaml").is_file()


def test_refuses_overwrite_higher_is_better_and_empty_background(runs, tmp_path):
    out = tmp_path / "out"
    fl.run(runs, out, "dark_fill", "pixel", "lpips", 4.0)
    with pytest.raises(FileExistsError):
        fl.run(runs, out, "dark_fill", "pixel", "lpips", 4.0)
    fl.run(runs, out, "dark_fill", "pixel", "lpips", 4.0, overwrite=True)
    with pytest.raises(ValueError, match="lower-is-better"):
        fl.run(runs, tmp_path / "o2", "dark_fill", "pixel", "ssim", 4.0)
    with pytest.raises(ValueError, match="no 'screentone' samples"):
        fl.run(runs, tmp_path / "o3", "screentone", "pixel", "lpips", 4.0)


def test_limit_and_wrong_data_root(runs, tmp_path):
    s = fl.run(runs, tmp_path / "o", "dark_fill", "box", "mae", 4.0, limit=4)
    assert s["all"]["n"] == 4
    other = tmp_path / "other"
    for smp in SAMPLES:  # same ids, but the pixel mask is the box: the recorded hole size no longer matches
        save_sample(other, Sample(smp.sample_id, smp.input, smp.target, smp.mask_box, smp.mask_box, smp.meta))
    with pytest.raises(ValueError, match="hole has"):
        fl.run(runs, tmp_path / "o4", "dark_fill", "pixel", "lpips", 4.0, data_root=str(other))


def test_failed_overwrite_keeps_the_old_result(runs, tmp_path):
    out = tmp_path / "out"
    fl.run(runs, out, "dark_fill", "pixel", "lpips", 4.0)
    before = (out / "summary.json").read_text()
    with pytest.raises(ValueError, match="at least 3"):  # fails after the samples are read
        fl.run(runs, out, "dark_fill", "pixel", "lpips", 4.0, limit=2, overwrite=True)
    assert (out / "summary.json").read_text() == before
    with pytest.raises(ValueError, match="at least 3"):  # limit=0 is a limit, not "no limit"
        fl.run(runs, tmp_path / "o0", "dark_fill", "pixel", "lpips", 4.0, limit=0)


def test_constant_input_gives_null_rho_and_valid_json(runs, tmp_path):
    rows = [{"flatness_std": 0.0, "gap_b_minus_a": g, "a": 0.1, "b": 0.1 + g} for g in (0.1, 0.2, 0.3)]
    s = fl.summarize(rows, 4.0)
    assert s["spearman_flatness_vs_gap"] == {"rho": None, "p": None}
    json.dumps(s, allow_nan=False)  # no NaN anywhere


def test_background_must_match_the_sample(runs, tmp_path):
    meta = tmp_path / "data" / "d0" / "meta.json"
    m = json.loads(meta.read_text())
    meta.write_text(json.dumps({**m, "background": "screentone"}))
    with pytest.raises(ValueError, match="meta.json says 'screentone'"):
        fl.run(runs, tmp_path / "o", "dark_fill", "pixel", "lpips", 4.0)


def test_main_debug_replaces_its_own_folder_and_records_the_command(runs, tmp_path, capsys):
    out = tmp_path / "flat_debug"
    argv = ["--runs", *runs, "--debug", "--out", str(out)]
    fl.main(argv)
    fl.main(argv)  # a second debug run replaces the first without --overwrite
    assert "near-uniform" in capsys.readouterr().out
    cfg = yaml.safe_load((out / "config.yaml").read_text())
    assert cfg["command"] == "python -m src.experiments.inpainting.flatness " + shlex.join(argv)  # argv, not sys.argv
    real = tmp_path / "flat_real"
    fl.main(["--runs", *runs, "--out", str(real)])
    with pytest.raises(FileExistsError):  # a non-debug folder still needs --overwrite
        fl.main(["--runs", *runs, "--out", str(real)])
