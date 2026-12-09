"""Paired page-level bootstrap (src/eval/bootstrap.py) and the run comparison CLI (compare.py)."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.eval.bootstrap import cluster_weights, diff_replicates, interval, replicates
from src.eval.image_metrics import psnr_from_mse
from src.experiments.inpainting.compare import compare, main
from src.experiments.inpainting.run_eval import CSV_FIELDS, run, summarize

# ------------------------------------------------------------------ cluster weights


def test_weights_deterministic_and_stratum_sizes_kept():
    clusters = ["p0", "p0", "p1", "p2", "q0", "q1", "q1"]
    strata = ["a", "a", "a", "a", "b", "b", "b"]
    W1 = cluster_weights(clusters, strata, 500, seed=3)
    assert np.array_equal(W1, cluster_weights(clusters, strata, 500, seed=3))
    assert not np.array_equal(W1, cluster_weights(clusters, strata, 500, seed=4))
    # stratum a has 3 pages: every replicate draws exactly 3 pages there, b draws 2
    pages_a = W1[:, 0] + W1[:, 2] + W1[:, 3]  # one column per page (p0 counted once)
    pages_b = W1[:, 4] + W1[:, 5]
    assert (pages_a == 3).all() and (pages_b == 2).all()


def test_page_crops_are_drawn_together():
    W = cluster_weights(["p0", "p0", "p1", "p2"], ["a"] * 4, 1000, seed=0)
    assert np.array_equal(W[:, 0], W[:, 1])  # the two crops of page p0 always share a count
    assert (W[:, 0] != W[:, 2]).any()


def test_weights_reject_bad_input():
    with pytest.raises(ValueError):
        cluster_weights(["a"], ["x", "y"], 10, 0)
    with pytest.raises(ValueError):
        cluster_weights(["a"], ["x"], 0, 0)


# ------------------------------------------------------------------ replicates and differences


def _W(n=40, n_boot=2000, seed=0):
    return cluster_weights([f"p{i // 2}" for i in range(n)], ["a"] * n, n_boot, seed)


def test_identical_conditions_give_zero_difference():
    x = np.random.default_rng(0).uniform(0, 50, 40)
    W = _W()
    for metric in ("mae", "ssim", "psnr"):
        point, reps = diff_replicates(metric, x, x.copy(), W)
        assert point == 0 and interval(reps) == (0.0, 0.0)


def test_constant_shift_recovered():
    rng = np.random.default_rng(1)
    a = rng.uniform(5, 50, 40)
    b = a + 5 + rng.normal(0, 1, 40)
    point, reps = diff_replicates("mae", a, b, _W())
    lo, hi = interval(reps)
    assert point == pytest.approx(5, abs=0.5) and lo < point < hi and lo > 0


def test_group_psnr_matches_summarize():
    mse = np.array([0.0, 10.0, 40.0, 25.0])
    rows = [{"background": "x", "inference_mask": "box", "mae": 1.0, "mse": m, "psnr": psnr_from_mse(m),
             "ssim": 0.9, "lpips": 0.1, "seconds": 0.0} for m in mse]
    point, reps = replicates("psnr", mse, _W(4))
    assert point == pytest.approx(summarize(rows)["x"]["box"]["psnr"])
    # and the PSNR difference comes from the mean MSEs, not from per-sample PSNR
    d, _ = diff_replicates("psnr", mse, mse * 2, _W(4))
    assert d == pytest.approx(-10 * np.log10(2))


# ------------------------------------------------------------------ compare on fake runs

SAMPLES = [(f"s{i:02d}", "Book", i // 2, ["white_bubble", "screentone"][i % 2]) for i in range(12)]
MASKS = ["pixel", "pixel_dil5", "box"]


def _fake_run(root: Path, name: str, mae_shift: float = 0.0, device="cuda", gpu="Tesla V100", samples=SAMPLES,
              eval_px=500, hole_px=100, masks=MASKS, summary=True, run_name=None, eval_region="E5") -> Path:
    d = root / name
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    with open(d / "per_sample.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for sid, book, page, bg in samples:
            for m in masks:
                mae = rng.uniform(5, 30) + mae_shift
                mse = mae ** 2
                w.writerow({"sample_id": sid, "book": book, "page": page, "background": bg, "inference_mask": m,
                            "eval_px": eval_px, "hole_px": hole_px, "mae": mae, "mse": mse, "psnr": psnr_from_mse(mse),
                            "ssim": 0.8, "lpips": 0.2, "pred_outside_maxdiff": 0, "seconds": 0.01})
    if summary:
        (d / "summary.json").write_text(json.dumps({
            "run_name": run_name or name, "inference_masks": masks, "eval_region": eval_region,
            "inpainter": {"name": name, "sha256": "ab" * 32},
            "environment": {"device": device, "gpu": gpu, "git_commit": "abc"}}))
    return d


def _csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_compare_end_to_end(tmp_path):
    a = _fake_run(tmp_path, "telea")
    b = _fake_run(tmp_path, "big_lama", mae_shift=-4)
    out = tmp_path / "cmp"
    s = compare([a, b], out, n_boot=300, seed=0)
    assert s["groups"]["all"] == {"n": 12, "n_pages": 6}  # each page holds one crop of each type
    assert s["groups"]["screentone"] == {"n": 6, "n_pages": 6}
    assert s["runs"][1]["max_pred_outside_maxdiff"] == 0 and s["runs"][0]["gpu"] == "Tesla V100"
    table = _csv(out / "table.csv")
    assert len(table) == 2 * 3 * 3 * 4  # runs x masks x groups (2 types + all) x metrics
    comps = _csv(out / "comparisons.csv")
    lower = [c for c in comps if c["kind"] == "run" and c["metric"] == "mae" and c["background"] == "all"]
    assert len(lower) == 3 and all(c["favours"] == "b" for c in lower)  # big_lama's MAE is 4 lower
    assert all(float(c["diff"]) == pytest.approx(-4) for c in lower)
    masks = [c for c in comps if c["kind"] == "mask"]
    assert len(masks) == 2 * 3 * 3 * 4  # runs x mask pairs x groups x metrics
    # H4 rows name the run in their own column; run rows name the mask
    assert {c["run"] for c in masks} == {"telea", "big_lama"} and {c["inference_mask"] for c in masks} == {""}
    assert {c["a"] for c in masks} <= set(MASKS) and {c["run"] for c in lower} == {""}
    assert yaml.safe_load((out / "config.yaml").read_text())["n_boot"] == 300
    # point estimates equal the plain means of the CSV
    mae_all = [float(r["mae"]) for r in _csv(a / "per_sample.csv") if r["inference_mask"] == "box"]
    row = next(r for r in table if (r["run"], r["inference_mask"], r["background"], r["metric"]) ==
               ("telea", "box", "all", "mae"))
    assert float(row["estimate"]) == pytest.approx(np.mean(mae_all))
    with pytest.raises(FileExistsError):
        compare([a, b], out, n_boot=300)
    compare([a, b], out, n_boot=300, overwrite=True)


@pytest.mark.parametrize("kw, match", [
    ({"summary": False}, "incomplete"),
    ({"samples": SAMPLES[:-1]}, "different samples"),
    ({"eval_px": 501}, "eval_px"),
    ({"gpu": "Tesla P100"}, "same hardware"),
    ({"device": "mps", "gpu": None}, "same hardware"),
    ({"masks": ["pixel", "box"]}, "different inference masks"),
    ({"hole_px": 101}, "hole_px"),
    ({"eval_region": "E3"}, "evaluation region"),
    ({"samples": [(sid, b, p, "line_art") for sid, b, p, _ in SAMPLES]}, "background"),
    ({"samples": [(sid, "Other", p, bg) for sid, _, p, bg in SAMPLES]}, "book"),
    ({"samples": [(sid, b, p + 1, bg) for sid, b, p, bg in SAMPLES]}, "page"),
    ({"run_name": "telea"}, "names must differ"),
    ({"samples": [(sid, "", p, bg) for sid, _, p, bg in SAMPLES]}, "lack book/page"),
    ({"samples": [(sid, b, "", bg) for sid, b, _, bg in SAMPLES]}, "lack book/page"),
])
def test_compare_refuses_unpaired_runs(tmp_path, kw, match):
    a = _fake_run(tmp_path, "telea")
    b = _fake_run(tmp_path, "big_lama", **kw)
    with pytest.raises((ValueError, FileNotFoundError), match=match):
        compare([a, b], tmp_path / "cmp", n_boot=10)
    assert not (tmp_path / "cmp").exists()  # nothing written before the checks pass


def _drop_last_row(run_dir: Path) -> None:
    lines = (run_dir / "per_sample.csv").read_text().splitlines()
    (run_dir / "per_sample.csv").write_text("\n".join(lines[:-1]) + "\n")


def test_compare_refuses_a_missing_row(tmp_path):
    a = _fake_run(tmp_path, "telea")
    b = _fake_run(tmp_path, "big_lama")
    _drop_last_row(b)  # one sample loses its box row but keeps the others
    with pytest.raises(ValueError, match="every sample x inference mask"):
        compare([a, b], tmp_path / "cmp", n_boot=10)
    (b / "per_sample.csv").write_text((b / "per_sample.csv").read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="no rows"):
        compare([a, b], tmp_path / "cmp", n_boot=10)


def test_earlier_result_kept_when_a_check_fails(tmp_path):
    a = _fake_run(tmp_path, "telea")
    b = _fake_run(tmp_path, "big_lama")
    out = tmp_path / "cmp"
    compare([a, b], out, n_boot=20)
    with pytest.raises(ValueError, match="n_boot"):
        compare([a, b], out, n_boot=0, overwrite=True)
    assert (out / "summary.json").is_file()  # the bad call failed before clearing anything


def test_no_interval_when_every_type_has_one_page(tmp_path):
    """Each type drawn from one page: no replicate can differ, so "all" gets no interval either."""
    one_each = [("s0", "B", 0, "white_bubble"), ("s1", "B", 1, "screentone"), ("s2", "B", 2, "line_art")]
    a = _fake_run(tmp_path, "telea", samples=one_each)
    b = _fake_run(tmp_path, "big_lama", mae_shift=-1, samples=one_each)
    compare([a, b], tmp_path / "cmp", n_boot=50)
    rows = _csv(tmp_path / "cmp" / "comparisons.csv") + _csv(tmp_path / "cmp" / "table.csv")
    assert all(r["ci_low"] == "" for r in rows)
    assert all(r.get("favours", "") == "" for r in rows)


def test_all_exact_psnr_group_has_no_interval():
    point, reps = replicates("psnr", np.zeros(6), _W(6, n_boot=20))
    assert point is None and interval(reps) == (None, None)


def test_role_reaches_the_summary(tmp_path):
    a = _fake_run(tmp_path, "telea")
    b = _fake_run(tmp_path, "white_fill")
    summ = json.loads((b / "summary.json").read_text())
    summ["inpainter"]["role"] = "reference row, not a hypothesis condition"
    (b / "summary.json").write_text(json.dumps(summ))
    s = compare([a, b], tmp_path / "cmp", n_boot=10)
    assert s["runs"][1]["role"].startswith("reference") and s["runs"][0]["role"] is None


def test_no_interval_from_a_single_page(tmp_path):
    one_page = [("s00", "Book", 0, "white_bubble"), ("s01", "Book", 0, "white_bubble"),
                ("s02", "Book", 1, "screentone"), ("s03", "Book", 2, "screentone")]
    a = _fake_run(tmp_path, "telea", samples=one_page)
    b = _fake_run(tmp_path, "big_lama", mae_shift=-4, samples=one_page)
    compare([a, b], tmp_path / "cmp", n_boot=50)
    for row in _csv(tmp_path / "cmp" / "comparisons.csv"):
        assert (row["ci_low"] == "") == (row["background"] == "white_bubble")
        assert row["favours"] == "" or row["background"] != "white_bubble"


def test_compare_cli_debug(tmp_path, capsys):
    a = _fake_run(tmp_path, "telea")
    b = _fake_run(tmp_path, "white_fill", mae_shift=2)
    for _ in range(2):  # a debug run replaces the previous debug run
        main(["--runs", str(a), str(b), "--out", str(tmp_path / "cmp"), "--debug"])
    assert yaml.safe_load((tmp_path / "cmp_debug" / "config.yaml").read_text())["n_boot"] == 200
    assert "median 95% CI width" in capsys.readouterr().out


def test_compare_on_real_run_eval_output(tmp_path):
    """run_eval -> compare with Telea and the white-fill reference row on fake samples."""
    from tests.test_image_metrics import _cfg, make_samples
    make_samples(tmp_path / "samples", 4)
    runs = []
    for name in ("white_fill", "telea"):
        cfg = _cfg(tmp_path / "samples")
        cfg["inpainter"] = {"name": name} if name == "white_fill" else {"name": "telea", "radius": 3}
        cfg["run_name"] = name
        run(cfg, tmp_path / name)
        runs.append(tmp_path / name)
    s = compare(runs, tmp_path / "cmp", n_boot=50)
    assert s["groups"]["all"] == {"n": 4, "n_pages": 2}  # make_samples puts two crops on each page
    assert s["runs"][0]["inpainter"] == "white_fill"
