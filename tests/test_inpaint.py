"""LaMa loading for Exp. 1 (C1 big-lama, C2 community manga LaMa): signature check, SHA-256 pin, configs.

The fast tests use tiny TorchScript stubs, so no weights are needed. The real-checkpoint tests run
only with RUN_SLOW=1 and skip a checkpoint that hasn't been downloaded (scripts/download_models.py).
"""

import os
import random
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.pipeline.inpaint import (LamaInpainter, WhiteFillInpainter, build_inpainter, check_sha256_pin,
                                  sha256_file)

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "inpainting"
LAMA_CONFIGS = {"C1": CONFIGS / "big_lama.yaml", "C2": CONFIGS / "community_lama.yaml"}


# ------------------------------------------------------------------ TorchScript stubs

class ImgMask(torch.nn.Module):
    """big-lama's order and names; fills the hole with grey."""
    def forward(self, img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return mask * 0.5 + (1 - mask) * img


class ImageMask(torch.nn.Module):
    """Sanster's outer wrapper naming."""
    def forward(self, image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return mask * 0.5 + (1 - mask) * image


class MaskImage(torch.nn.Module):
    """The wrong order for LamaInpainter."""
    def forward(self, mask: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        return mask * 0.5 + (1 - mask) * image


def _save(module: torch.nn.Module, path: Path) -> Path:
    torch.jit.save(torch.jit.script(module), str(path))
    return path


def _crop_and_hole(size=(64, 72)):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (*size, 3), dtype=np.uint8)
    mask = np.zeros(size, np.uint8)
    mask[20:40, 30:50] = 255
    return img, mask


def test_stub_img_mask_loads_and_keeps_outside(tmp_path):
    path = _save(ImgMask(), tmp_path / "stub.pt")
    inpainter, record = build_inpainter({"name": "lama", "weights": str(path)})
    assert record["sha256"] == sha256_file(path) and record["forward_args"] == ["img", "mask"]
    img, mask = _crop_and_hole((61, 70))  # not a multiple of 8: exercises the reflect padding
    out = inpainter.inpaint(img, mask)
    hole = mask > 127
    assert np.array_equal(out[~hole], img[~hole])
    assert (out[hole] == 128).all()


def test_image_mask_naming_accepted(tmp_path):
    assert LamaInpainter(_save(ImageMask(), tmp_path / "stub.pt")).forward_args == ["image", "mask"]


def test_wrong_order_fails_at_load(tmp_path):
    with pytest.raises(ValueError, match=r"forward\(mask, image\)"):
        LamaInpainter(_save(MaskImage(), tmp_path / "stub.pt"))


def test_sha256_pin(tmp_path):
    path = _save(ImgMask(), tmp_path / "stub.pt")
    with pytest.raises(ValueError, match="does not match"):
        build_inpainter({"name": "lama", "weights": str(path), "sha256": "0" * 64})
    _, record = build_inpainter({"name": "lama", "weights": str(path), "sha256": sha256_file(path).upper() + " "})
    assert record["sha256"] == sha256_file(path)


def test_sha256_pin_checked_before_loading(tmp_path):
    """A file that isn't TorchScript: loading it would raise a different error, so this proves the order."""
    junk = tmp_path / "junk.pt"
    junk.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="does not match"):
        build_inpainter({"name": "lama", "weights": str(junk), "sha256": "0" * 64})


@pytest.mark.parametrize("bad", ["0x" + "a" * 62, "a" * 63, "a" * 65, "g" * 64, "a" * 32 + "_" + "a" * 31, 31, None])
def test_sha256_pin_format(bad, tmp_path):
    with pytest.raises(ValueError, match="64 hex"):
        check_sha256_pin(bad)
    path = _save(ImgMask(), tmp_path / "stub.pt")
    with pytest.raises(ValueError, match="64 hex"):  # a bad pin is a config error, not a hash mismatch
        build_inpainter({"name": "lama", "weights": str(path), "sha256": bad})


def test_sha256_pin_rejected_for_telea():
    with pytest.raises(ValueError, match="Telea"):
        build_inpainter({"name": "telea", "radius": 3, "sha256": "0" * 64})


def test_white_fill_reference_row():
    img = np.random.default_rng(0).integers(0, 256, (40, 48, 3), dtype=np.uint8)
    mask = np.zeros((40, 48), np.uint8)
    mask[10:20, 5:30] = 255
    inpainter, record = build_inpainter({"name": "white_fill"})
    assert isinstance(inpainter, WhiteFillInpainter) and record["name"] == "white_fill"
    assert "reference" in record["role"]
    out = inpainter.inpaint(img, mask)
    assert (out[mask > 127] == 255).all()
    assert np.array_equal(out[mask == 0], img[mask == 0])  # nothing changes outside the hole
    assert not np.shares_memory(out, img)
    with pytest.raises(ValueError, match="white_fill"):
        build_inpainter({"name": "white_fill", "sha256": "0" * 64})


def test_caveat_goes_into_the_record(tmp_path):
    path = _save(ImgMask(), tmp_path / "stub.pt")
    _, record = build_inpainter({"name": "lama", "weights": str(path), "caveat": "unknown data"})
    assert record["caveat"] == "unknown data"
    assert "caveat" not in build_inpainter({"name": "lama", "weights": str(path)})[1]


def test_conditions_are_scored_the_same_way():
    telea = yaml.safe_load((CONFIGS / "telea.yaml").read_text())
    for cid, p in LAMA_CONFIGS.items():
        cfg = yaml.safe_load(p.read_text())
        assert cfg["metrics"] == telea["metrics"], cid
        assert cfg["inference_masks"] == telea["inference_masks"], cid
        assert cfg["data"] == telea["data"] and cfg["seed"] == telea["seed"], cid
        inp = cfg["inpainter"]
        assert inp["name"] == "lama" and check_sha256_pin(inp["sha256"]) == inp["sha256"], cid
        assert cfg["warmup_runs"] >= 1, cid
    white = yaml.safe_load((CONFIGS / "white_fill.yaml").read_text())
    assert white["inpainter"] == {"name": "white_fill"}
    assert {k: v for k, v in white.items() if k not in ("run_name", "inpainter")} == \
        {k: v for k, v in telea.items() if k not in ("run_name", "inpainter")}
    caveat = yaml.safe_load(LAMA_CONFIGS["C2"].read_text())["inpainter"]["caveat"]
    assert "Manga109" in caveat and "OpenMantra" in caveat
    assert "caveat" not in yaml.safe_load(LAMA_CONFIGS["C1"].read_text())["inpainter"]


# ------------------------------------------------------------------ real checkpoints (slow)

def _real_cfg(cid: str) -> dict:
    if os.environ.get("RUN_SLOW") != "1":
        pytest.skip("set RUN_SLOW=1 to run the real LaMa checkpoints")
    cfg = yaml.safe_load(LAMA_CONFIGS[cid].read_text())
    root = Path(__file__).resolve().parents[1]
    weights = root / cfg["inpainter"]["weights"]
    if not weights.exists():
        pytest.skip(f"{weights} missing: run scripts/download_models.py")
    cfg["inpainter"]["weights"] = str(weights)
    return cfg


@pytest.mark.parametrize("cid", ["C1", "C2"])
def test_real_checkpoint_runs_and_keeps_outside(cid):
    cfg = _real_cfg(cid)
    inpainter, record = build_inpainter(cfg["inpainter"])
    assert record["sha256"] == cfg["inpainter"]["sha256"]
    from src.data.mock_manga109 import make_page
    page, _ = make_page(random.Random(0), 512, 512)
    img = np.array(page.convert("RGB"))[100:350, 100:351].copy()  # 250x251, padded path
    mask = np.zeros(img.shape[:2], np.uint8)
    mask[80:170, 110:140] = 255
    out = inpainter.inpaint(img, mask)
    hole = mask > 127
    assert np.array_equal(out[~hole], img[~hole])
    assert np.abs(out[hole].astype(int) - img[hole].astype(int)).mean() > 1
    # Swapping the raw call's arguments must fail, not give a quietly wrong image.
    t_img = torch.from_numpy(img).permute(2, 0, 1)[None].float().div(255)
    t_mask = torch.from_numpy(hole).float()[None, None]
    with pytest.raises(RuntimeError, match="channels"), torch.no_grad():
        inpainter.model(t_mask, t_img)


@pytest.mark.parametrize("cid", ["C1", "C2"])
def test_real_checkpoint_through_run_eval(cid, tmp_path):
    from src.experiments.inpainting.run_eval import run
    from tests.test_image_metrics import _rows, make_samples
    cfg = _real_cfg(cid)
    make_samples(tmp_path / "samples", 3)
    cfg["data"]["root"] = str(tmp_path / "samples")
    cfg["metrics"]["lpips_pretrained"] = False
    cfg["device"] = "cpu"
    cfg["warmup_runs"] = 1
    out = tmp_path / "run"
    summary = run(cfg, out)
    rows = _rows(out / "per_sample.csv")
    assert len(rows) == 9 and all(r["pred_outside_maxdiff"] == "0" for r in rows)
    saved = yaml.safe_load((out / "config.yaml").read_text())
    assert saved["inpainter_record"]["sha256"] == cfg["inpainter"]["sha256"]
    assert summary["inpainter"]["forward_args"][1] == "mask"
    if cid == "C2":  # the caveat travels with the numbers
        assert "Manga109" in summary["inpainter"]["caveat"]
        assert "Manga109" in saved["inpainter_record"]["caveat"]
