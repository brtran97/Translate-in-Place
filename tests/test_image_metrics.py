"""CPU tests for the Exp. 1 image metrics, the sample format, and the evaluation runner.

LPIPS uses a randomly initialized backbone here (no download). The real-weights test is
skipped unless RUN_SLOW=1 (downloads AlexNet, ~230 MB, into TORCH_HOME once).
"""

import csv
import json
import math
import os
import random
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw

from src.data.mock_manga109 import _draw_screentone, make_page
from src.data.synth.io import Sample, iter_samples, load_sample, save_sample
from src.eval.image_metrics import (LPIPSBox, check_outside, composite, eval_region, lpips_box,
                                    masked_mae_psnr, masked_ssim, psnr_from_mse, score, ssim_map)
from src.experiments.inpainting.run_eval import inference_mask, main, run, summarize

RNG = np.random.default_rng(0)


def noise_img(h=96, w=96, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def rect(h, w, y0, y1, x0, x1):
    m = np.zeros((h, w), bool)
    m[y0:y1, x0:x1] = True
    return m


# ------------------------------------------------------------------ region, composite, checks

def test_eval_region_is_box_union_dilated_pixel():
    pix = rect(64, 64, 30, 32, 30, 32)
    box = rect(64, 64, 10, 20, 10, 20)
    E = eval_region(pix, box, 5)
    assert E[10:20, 10:20].all() and E[25:37, 25:37].all()
    assert not E[24, 30] and not E[37, 30] and E.sum() == 100 + 12 * 12


def test_composite_keeps_original_outside_mask():
    img, pred = noise_img(seed=1), noise_img(seed=2)
    hole = rect(96, 96, 10, 40, 10, 40)
    out = composite(pred, img, hole)
    assert np.array_equal(out[hole], pred[hole]) and np.array_equal(out[~hole], img[~hole])


def test_check_outside_tolerance():
    a = np.full((96, 96, 3), 100, np.uint8)
    b = a.copy()
    region = rect(96, 96, 0, 10, 0, 10)
    b[5, 5] = 0
    check_outside(a, b, region)  # inside the region: fine
    b[50, 50] = 103
    with pytest.raises(ValueError, match="differ outside"):
        check_outside(a, b, region)
    check_outside(a, b, region, tol=3)


# ------------------------------------------------------------------ MAE / PSNR

def test_identical_images():
    img = noise_img()
    region = rect(96, 96, 20, 60, 20, 60)
    r = score(img, img.copy(), region, LPIPSBox(pretrained=False))
    assert r["mae"] == 0 and r["psnr"] is None and r["ssim"] == pytest.approx(1.0)
    assert r["lpips"] == pytest.approx(0.0, abs=1e-6) and r["eval_px"] == 1600


def test_constant_error_inside_region_only_counts_region():
    target = np.full((96, 96, 3), 100, np.uint8)
    pred = target.copy()
    region = rect(96, 96, 20, 60, 20, 60)
    pred[region] = 110
    r = masked_mae_psnr(pred, target, region)
    assert r["mae"] == pytest.approx(10.0) and r["psnr"] == pytest.approx(20 * math.log10(25.5))
    assert r["psnr"] == pytest.approx(28.13, abs=0.01)
    pred[~region] = 0  # errors outside E don't move MAE/PSNR
    assert masked_mae_psnr(pred, target, region) == r


def test_leftover_text_outside_tight_mask_counts():
    """A tight inference mask leaves text edges behind; they sit inside E and count as error."""
    target = np.full((64, 64, 3), 255, np.uint8)
    inp = target.copy()
    inp[20:44, 30:34] = 0           # glyph stroke
    inp[20:44, 34] = 128            # anti-aliased edge the pixel mask missed
    mask_pixel = rect(64, 64, 20, 44, 30, 34)
    E = eval_region(mask_pixel, mask_pixel, 5)
    perfect_fill = composite(target, inp, mask_pixel)  # ideal fill inside the hole, edge left over
    assert masked_mae_psnr(perfect_fill, target, E)["mae"] > 0
    assert masked_mae_psnr(composite(target, inp, E), target, E)["mae"] == 0


# ------------------------------------------------------------------ SSIM

def test_ssim_map_matches_torchmetrics_interior():
    import torch
    from torchmetrics.functional.image import structural_similarity_index_measure as tm_ssim
    a = noise_img(80, 80, 3)
    b = np.clip(a.astype(int) + RNG.integers(-40, 40, a.shape), 0, 255).astype(np.uint8)
    ours = ssim_map(a, b)[5:-5, 5:-5].mean()
    t = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None].double()  # noqa: E731
    theirs = float(tm_ssim(t(a), t(b), gaussian_kernel=True, sigma=1.5, kernel_size=11, data_range=255.0))
    assert ours == pytest.approx(theirs, abs=1e-4)


def test_ssim_ring():
    target = noise_img(96, 96, 4)
    region = rect(96, 96, 40, 56, 40, 56)
    base = masked_ssim(target.copy(), target, region)
    near = target.copy()
    near[38, 48] = 255 - near[38, 48]   # 2 px outside E: inside the 5 px ring
    far = target.copy()
    far[10, 10] = 255 - far[10, 10]     # far outside the ring
    assert masked_ssim(near, target, region) < base
    assert masked_ssim(far, target, region) == base


# ------------------------------------------------------------------ LPIPS

def test_lpips_box_size_and_clipping():
    assert lpips_box(rect(512, 512, 100, 110, 200, 205)) == (73, 137, 171, 235)  # enlarged to 64x64
    y0, y1, x0, x1 = lpips_box(rect(512, 512, 0, 5, 505, 512))                   # shifted inside at the corner
    assert (y0, y1, x0, x1) == (0, 64, 448, 512)
    assert lpips_box(rect(512, 512, 100, 300, 100, 400)) == (84, 316, 84, 416)    # padded by 16
    assert lpips_box(rect(40, 40, 10, 20, 10, 20)) == (0, 40, 0, 40)            # image smaller than 64


def test_lpips_ignores_changes_outside_box():
    target = noise_img(256, 256, 5)
    region = rect(256, 256, 120, 130, 120, 130)
    m = LPIPSBox(pretrained=False)
    pred = target.copy()
    pred[region] = 0
    base = m(pred, target, region)
    pred[0:20, 0:20] = 255  # outside the 64x64 box
    assert m(pred, target, region) == pytest.approx(base, abs=1e-6) and base > 0


@pytest.mark.skipif(os.environ.get("RUN_SLOW") != "1", reason="set RUN_SLOW=1 (downloads AlexNet)")
def test_lpips_real_weights():
    target = noise_img(128, 128, 6)
    region = rect(128, 128, 40, 80, 40, 80)
    m = LPIPSBox(pretrained=True)
    assert m(target.copy(), target, region) == pytest.approx(0.0, abs=1e-6)
    pred = target.copy()
    pred[region] = 128
    assert m(pred, target, region) > 0.05


# ------------------------------------------------------------------ fake samples (mock Manga109 crops + drawn strokes)

def _add_text(target: np.ndarray, x: int, y: int, rng: random.Random) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw a vertical 'column' of black glyph strokes with a white outline. Returns input, mask_pixel, mask_box."""
    pil = Image.fromarray(target)
    d = ImageDraw.Draw(pil)
    for i in range(rng.randint(3, 6)):
        cy = y + i * 18
        d.rectangle((x, cy, x + 12, cy + 12), outline=255, width=5)  # white halo first
        d.line((x + 2, cy + 6, x + 10, cy + 6), fill=0, width=3)
        d.line((x + 6, cy + 1, x + 6, cy + 11), fill=0, width=3)
    inp = np.array(pil)
    mask_pixel = (inp != target).any(axis=2)
    ys, xs = np.nonzero(mask_pixel)
    mask_box = np.zeros_like(mask_pixel)
    mask_box[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
    return inp, mask_pixel, mask_box


def make_samples(root: Path, n: int = 3) -> list[Sample]:
    out = []
    for i in range(n):
        rng = random.Random(i)
        if i % 3 == 0:  # white bubble
            target = np.full((128, 128, 3), 255, np.uint8)
            bg = "white_bubble"
        elif i % 3 == 1:  # screentone
            g = np.full((128, 128), 255, np.uint8)
            _draw_screentone(g, (0, 0, 128, 128), period=6)
            target, bg = np.repeat(g[:, :, None], 3, axis=2), "screentone"
        else:  # mock page crop with line art
            page, _ = make_page(rng, 512, 512)
            target, bg = np.array(page)[100:228, 100:228].copy(), "line_art"
        inp, mp, mb = _add_text(target, 50, 20, rng)
        s = Sample(f"s{i:03d}", inp, target, mp, mb, {"background": bg, "book": "Mock", "page": i // 2})
        save_sample(root, s)
        out.append(s)
    return out


def test_sample_roundtrip_and_validation(tmp_path):
    orig = make_samples(tmp_path, 2)
    loaded = list(iter_samples(tmp_path))
    assert [s.sample_id for s in loaded] == ["s000", "s001"]
    for a, b in zip(orig, loaded):
        assert np.array_equal(a.input, b.input) and np.array_equal(a.mask_pixel, b.mask_pixel)
        assert b.background == a.background
    meta = tmp_path / "s000" / "meta.json"
    meta.write_text(json.dumps({"background": "sky"}))
    with pytest.raises(ValueError, match="background"):
        load_sample(tmp_path / "s000")
    meta.write_text(json.dumps({"background": "white_bubble"}))
    Image.fromarray(np.zeros((128, 128), np.uint8)).save(tmp_path / "s000" / "mask_box.png")
    with pytest.raises(ValueError, match="outside mask_box"):
        load_sample(tmp_path / "s000")


def test_inference_masks_nest():
    rng = random.Random(0)
    target = np.full((128, 128, 3), 255, np.uint8)
    inp, mp, mb = _add_text(target, 50, 20, rng)
    s = Sample("x", inp, target, mp, mb, {"background": "white_bubble"})
    pix, dil, box = (inference_mask(s, m) for m in ("pixel", "pixel_dil5", "box"))
    assert pix.sum() < dil.sum() and (pix & ~dil).sum() == 0 and np.array_equal(box, mb)
    with pytest.raises(ValueError):
        inference_mask(s, "blob")


# ------------------------------------------------------------------ runner

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "inpainting" / "telea.yaml"


def _cfg(root: Path) -> dict:
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["data"]["root"] = str(root)
    cfg["metrics"]["lpips_pretrained"] = False
    cfg["device"] = "cpu"
    return cfg


def _rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _use_inpainter(monkeypatch, inpainter, name="fake"):
    """Make run() use `inpainter` instead of the configured one."""
    import src.pipeline.inpaint as inpaint_mod
    monkeypatch.setattr(inpaint_mod, "build_inpainter", lambda cfg, device="cpu": (inpainter, {"name": name}))


class Identity:
    """Leaves the text in."""
    def inpaint(self, img, mask):
        return img.copy()


class Oracle:
    """Test-only: fills the hole with the clean ground-truth target, so every score must be perfect."""
    def __init__(self, samples):
        self.samples = samples

    def inpaint(self, img, mask):
        s = next(s for s in self.samples if np.array_equal(s.input, img))
        return np.where(mask[:, :, None] > 127, s.target, img)


def test_run_eval_end_to_end(tmp_path):
    make_samples(tmp_path / "samples", 3)
    out = tmp_path / "run"
    cfg = _cfg(tmp_path / "samples")
    summary = run(cfg, out)
    rows = _rows(out / "per_sample.csv")
    assert len(rows) == 9 and {r["inference_mask"] for r in rows} == {"pixel", "pixel_dil5", "box"}
    assert summary["n_samples"] == 3 and summary["inpainter"] == {"name": "telea", "radius": 3}
    assert set(summary["results"]) == {"all", "white_bubble", "screentone", "line_art"}
    assert summary["results"]["all"]["box"]["n"] == 3
    assert summary["environment"]["device"] == "cpu"
    assert all(r["pred_outside_maxdiff"] == "0" for r in rows)  # Telea leaves the outside alone
    assert [(r["book"], r["page"]) for r in rows[::3]] == [("Mock", "0"), ("Mock", "0"), ("Mock", "1")]
    saved = yaml.safe_load((out / "config.yaml").read_text())
    assert saved["inpainter_record"]["radius"] == 3
    assert summary["run_name"] == saved["run_name"] == cfg["run_name"]
    assert (out / "outputs" / "box" / "s000.png").is_file()
    # every row of a sample is scored on the same region E
    by_sample = {}
    for r in rows:
        by_sample.setdefault(r["sample_id"], set()).add(r["eval_px"])
    assert all(len(v) == 1 for v in by_sample.values())


def test_group_psnr_from_mean_mse_keeps_exact_fills():
    rows = [{"background": "white_bubble", "inference_mask": "box", "mae": 0.0, "mse": 0.0, "psnr": None,
             "ssim": 1.0, "lpips": 0.0, "seconds": 0.1},
            {"background": "white_bubble", "inference_mask": "box", "mae": 2.0, "mse": 10.0,
             "psnr": psnr_from_mse(10.0), "ssim": 0.9, "lpips": 0.1, "seconds": 0.1}]
    g = summarize(rows)["white_bubble"]["box"]
    assert g["n"] == 2 and g["n_exact"] == 1 and g["mse"] == 5.0
    assert g["psnr"] == pytest.approx(psnr_from_mse(5.0))  # the exact fill counts
    assert summarize(rows[:1])["white_bubble"]["box"]["psnr"] is None  # only if every sample is exact


def test_oracle_scores_perfect_on_textured_crops(tmp_path, monkeypatch):
    """Checks the evaluation code (masks, compositing, region, metrics), not any method:
    copying the ground truth into the hole must score perfectly for every inference mask."""
    samples = [s for s in make_samples(tmp_path / "samples", 3) if s.background != "white_bubble"]
    for s in list((tmp_path / "samples").iterdir()):
        if s.name not in {x.sample_id for x in samples}:
            shutil.rmtree(s)
    assert {s.background for s in samples} == {"screentone", "line_art"}

    _use_inpainter(monkeypatch, Oracle(samples), "oracle")
    run(_cfg(tmp_path / "samples"), tmp_path / "oracle")
    rows = _rows(tmp_path / "oracle" / "per_sample.csv")
    assert len(rows) == 6
    for r in rows:
        assert float(r["mae"]) == 0 and r["psnr"] == "" and float(r["ssim"]) == pytest.approx(1.0)
        assert float(r["lpips"]) == pytest.approx(0.0, abs=1e-6)

    _use_inpainter(monkeypatch, Identity(), "identity")
    run(_cfg(tmp_path / "samples"), tmp_path / "identity")
    assert all(float(r["mae"]) > 0 for r in _rows(tmp_path / "identity" / "per_sample.csv"))


def test_telea_beats_doing_nothing(tmp_path):
    """Checks C0's own code: Telea must actually remove text on an easy (white bubble) case."""
    s = make_samples(tmp_path, 1)[0]  # white bubble
    E = eval_region(s.mask_pixel, s.mask_box)
    from src.pipeline.inpaint import TeleaInpainter
    hole = (s.mask_box.astype(np.uint8)) * 255
    telea = composite(TeleaInpainter(3).inpaint(s.input, hole), s.input, s.mask_box)
    nothing = composite(Identity().inpaint(s.input, hole), s.input, s.mask_box)
    assert masked_mae_psnr(telea, s.target, E)["mae"] < 0.2 * masked_mae_psnr(nothing, s.target, E)["mae"]


def test_run_eval_rejects_bad_samples(tmp_path):
    make_samples(tmp_path / "samples", 1)
    tgt = tmp_path / "samples" / "s000" / "target.png"
    arr = np.array(Image.open(tgt))
    arr[0, 0] = 0  # input and target now differ far outside E
    Image.fromarray(arr).save(tgt)
    with pytest.raises(ValueError, match="input and target"):
        run(_cfg(tmp_path / "samples"), tmp_path / "run1")
    cfg = _cfg(tmp_path / "samples")
    cfg["metrics"]["outside_tol"] = 255
    cfg["inference_masks"] = ["pixel_dil9"]  # larger than E's 5 px dilation
    with pytest.raises(ValueError, match="outside the evaluation region"):
        run(cfg, tmp_path / "run2")


def test_inpainter_changing_pixels_outside_hole_fails(tmp_path, monkeypatch):
    class Shifted:  # e.g. a padding bug: the whole output moves by a pixel
        def inpaint(self, img, mask):
            return np.roll(img, 1, axis=1)

    make_samples(tmp_path / "samples", 2)
    _use_inpainter(monkeypatch, Shifted())
    with pytest.raises(ValueError, match="changed pixels outside the hole"):
        run(_cfg(tmp_path / "samples"), tmp_path / "run")


def test_out_dir_guard_and_overwrite(tmp_path):
    make_samples(tmp_path / "samples", 2)
    cfg, out = _cfg(tmp_path / "samples"), tmp_path / "run"
    run(cfg, out)
    (out / "outputs" / "box" / "stale.png").write_bytes(b"old")
    with pytest.raises(FileExistsError, match="--overwrite"):
        run(cfg, out)
    run(cfg, out, overwrite=True)
    assert not (out / "outputs" / "box" / "stale.png").exists()  # cleared, not mixed
    other = tmp_path / "not_a_run"
    other.mkdir()
    (other / "notes.txt").write_text("keep me")
    with pytest.raises(FileExistsError, match="no config.yaml"):
        run(cfg, other, overwrite=True)
    assert (other / "notes.txt").exists()


def test_missing_root_writes_nothing(tmp_path):
    with pytest.raises(FileNotFoundError):
        run(_cfg(tmp_path / "nowhere"), tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_half_written_sample_raises(tmp_path):
    make_samples(tmp_path / "samples", 2)
    (tmp_path / "samples" / "s001" / "meta.json").unlink()  # generator killed mid-write
    with pytest.raises(FileNotFoundError, match="meta.json"):
        list(iter_samples(tmp_path / "samples"))


def test_cli_debug(tmp_path):
    make_samples(tmp_path / "samples", 4)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(_cfg(tmp_path / "samples")))
    for _ in range(2):  # --debug overwrites its previous debug run
        main(["--config", str(cfg_path), "--debug", "--out-dir", str(tmp_path / "run_debug")])
    summary = json.loads((tmp_path / "run_debug" / "summary.json").read_text())
    assert summary["n_samples"] == 3 and summary["run_name"] == "telea_debug"


def test_cli_debug_never_clears_a_real_run(tmp_path):
    make_samples(tmp_path / "samples", 2)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(_cfg(tmp_path / "samples")))
    real = tmp_path / "telea"
    main(["--config", str(cfg_path), "--out-dir", str(real)])
    before = (real / "summary.json").read_text()
    with pytest.raises(FileExistsError, match="--overwrite"):
        main(["--config", str(cfg_path), "--debug", "--out-dir", str(real)])
    assert (real / "summary.json").read_text() == before
