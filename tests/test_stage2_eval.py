"""Step 5 of Exp. 1 stage 2: C3 and C4 are evaluated exactly like C1.

- configs/inpainting/c3.yaml / c4.yaml equal big_lama.yaml apart from run_name, weights and the SHA-256 pin, and
  point at the file train.py exports for train_c3 / train_c4;
- their pins are valid SHA-256 strings equal to the tracked export.json's (the 9,000-step final, PR #27/#28), and the
  4,000-step configs (c3/c4_step4000.yaml) differ only in run name, weights and pin, pinned to export_step004000.json;
- the real-page runner loads an exported model like C1: pin checked before anything is written, original pixels
  unchanged outside the hole, and its runs pair with others in `real_pages compare`.
(run_eval on an export is covered by test_lama_train_loop.py::test_val_equals_run_eval_and_compare_accepts_checks.)
Plan: plans/2026-12-10-step5-eval-prep.md (local).
"""

import copy
import csv
import json
from pathlib import Path

import pytest
import yaml

from src.experiments.inpainting import real_pages as rpg
from src.experiments.inpainting.lama_train import upstream as up
from src.experiments.inpainting.lama_train.train import export_weights_path, resolve_config
from src.pipeline.inpaint import check_sha256_pin
from tests.test_residual_text import StubDetector, StubOCR, _ids, _rp, _run, roots, stub_out_det  # noqa: F401

REPO = Path(__file__).resolve().parents[1]
CONDITIONS = ("c3", "c4")
PLACEHOLDER = "PENDING_export_json"
needs_clone = pytest.mark.skipif(not (up.LAMA_DIR / "saicinpainting").is_dir(),
                                 reason="third_party/lama missing: python scripts/download_models.py --train")


def _yaml(name: str) -> dict:
    return yaml.safe_load((REPO / "configs" / "inpainting" / f"{name}.yaml").read_text())


def _train(cond: str) -> dict:
    return resolve_config(_yaml(f"train_{cond}"))


def _export_json(cond: str) -> Path:
    """Where train.py writes the run's export sidecar (out_root / run_name / export.json)."""
    train = _train(cond)
    return REPO / train["out_root"] / train["run_name"] / "export.json"


# ---------------------------------------------------------------- configs

def test_c3_c4_eval_configs_match_c1():
    c1 = _yaml("big_lama")
    cfgs = {c: _yaml(c) for c in CONDITIONS}
    # An inpainter caveat, if ever added, must be the same in both (none was: option C's "tuned on C3, reused for C4"
    # is a report caveat, E1-40); C1 has none.
    assert "caveat" not in c1["inpainter"]
    assert cfgs["c3"]["inpainter"].get("caveat") == cfgs["c4"]["inpainter"].get("caveat")

    def strip(cfg: dict) -> dict:
        cfg = copy.deepcopy(cfg)
        del cfg["run_name"]
        for k in ("weights", "sha256", "caveat"):
            cfg["inpainter"].pop(k, None)
        return cfg

    for cond, cfg in cfgs.items():
        assert cfg["run_name"] == cond  # run_eval.sbatch / run_real.sbatch name runs after the config stem anyway
        assert strip(cfg) == strip(c1), f"{cond}.yaml must evaluate exactly like big_lama.yaml"
        train = _train(cond)
        assert train["condition"] == cond
        assert cfg["inpainter"]["weights"] == up.rel(export_weights_path(train["ckpt_root"], train["run_name"]))


def test_c3_c4_pin_format():
    with pytest.raises(ValueError):
        check_sha256_pin(PLACEHOLDER)  # an unfilled config is refused when loaded
    for cond in CONDITIONS:
        pin = _yaml(cond)["inpainter"]["sha256"]
        if pin != PLACEHOLDER:
            assert isinstance(pin, str), f"{cond}.yaml: quote the SHA-256 (YAML may read bare hex as a number)"
            assert check_sha256_pin(pin) == pin, f"{cond}.yaml: the pin must be 64 lower-case hex characters"


@pytest.mark.parametrize("cond", CONDITIONS)
def test_c3_c4_pin_matches_export(cond):
    path = _export_json(cond)
    assert path.is_file(), f"{path.relative_to(REPO)} is tracked (PR #28) and must exist"
    sidecar = json.loads(path.read_text())
    inp = _yaml(cond)["inpainter"]
    assert inp["sha256"] == sidecar["sha256"], f"{cond}.yaml: pin the SHA-256 from {path.relative_to(REPO)}"
    weights = sidecar["weights"]
    assert not Path(weights).is_absolute(), (
        f"{path.relative_to(REPO)} records an absolute path ({weights}); make it relative before committing")
    assert inp["weights"] == weights


@pytest.mark.parametrize("cond", CONDITIONS)
def test_step4000_configs_match_final_configs(cond):
    """The 4,000-step intermediate configs (E1-39) differ from c3/c4.yaml only in run_name, weights and pin.

    Their weights are the export copied aside before leg 2 (export_step004000/), pinned to the copied sidecar.
    """
    final, mid = _yaml(cond), _yaml(f"{cond}_step4000")
    assert mid["run_name"] == f"{cond}_step4000"
    assert mid["inpainter"]["weights"] == final["inpainter"]["weights"].replace("/export/", "/export_step004000/")
    for cfg in (final, mid):
        del cfg["run_name"]
    pins = (final["inpainter"].pop("sha256"), mid["inpainter"].pop("sha256"))
    final_weights = final["inpainter"]["weights"]
    for cfg in (final, mid):
        del cfg["inpainter"]["weights"]
    assert mid == final
    assert pins[0] != pins[1]
    assert isinstance(pins[1], str), f"{cond}_step4000.yaml: quote the SHA-256 (YAML may read bare hex as a number)"
    assert check_sha256_pin(pins[1]) == pins[1], f"{cond}_step4000.yaml: the pin must be 64 lower-case hex characters"
    sidecar = _export_json(cond).with_name("export_step004000.json")
    assert sidecar.is_file(), f"{sidecar.relative_to(REPO)} is tracked (PR #28) and must exist"
    side = json.loads(sidecar.read_text())
    assert side["source"]["step"] == 4000
    assert pins[1] == side["sha256"]
    # A verbatim copy of the step-4,000 export.json, so it names export/ (where the file was written), not export_step004000/.
    assert not Path(side["weights"]).is_absolute(), (
        f"{sidecar.relative_to(REPO)} records an absolute path ({side['weights']}); make it relative before committing")
    assert side["weights"] == final_weights


# ---------------------------------------------------------------- real pages with an exported model

TINY_G = dict(up.BIG_LAMA_GENERATOR, ngf=8, n_blocks=1, n_downsampling=2)


@pytest.fixture(scope="module")
def tiny_export(tmp_path_factory):
    import torch
    from src.experiments.inpainting.lama_train.export import export_generator
    torch.manual_seed(0)
    out = tmp_path_factory.mktemp("export") / "train_c4.pt"
    sidecar = export_generator(up.build_generator(TINY_G).state_dict(), out, generator_kwargs=TINY_G,
                               source={"kind": "test"}, trace_size=(64, 64), check_sizes=((64, 64), (40, 56)))
    return out, sidecar


def _lama_icfg(weights: Path, sha: str) -> dict:
    """c4.yaml's evaluation settings with another weights file and pin."""
    icfg = _yaml("c4")
    icfg["inpainter"].update(weights=str(weights), sha256=sha)
    icfg["inference_masks"] = ["pixel", "pixel_dil2", "box"]  # as in test_residual_text's runs, so compare pairs them
    return icfg


def _run_lama(rp, out: Path, icfg: dict):
    ids = _ids(rp)
    return rpg.run(icfg, rp, out, ids, rpg.text_sha(rpg.list_text(ids)), "test", "cpu",
                   det=StubDetector(rp), ocr=StubOCR(), out_det=stub_out_det, log=lambda *a: None)


@needs_clone
def test_real_pages_run_with_lama_export(roots, tmp_path, tiny_export):  # noqa: F811
    weights, sidecar = tiny_export
    rp = _rp(roots, tmp_path)
    icfg = _lama_icfg(weights, sidecar["sha256"])
    assert icfg["warmup_runs"] == 2
    out = tmp_path / "c4_real"
    _run_lama(rp, out, icfg)

    rec = yaml.safe_load((out / "config.yaml").read_text())
    assert rec["complete"] is True
    assert rec["inpainter_record"]["sha256"] == sidecar["sha256"]
    assert rec["inpainter_record"]["forward_args"] == ["img", "mask"]
    with open(out / "per_page.csv", newline="") as f:
        pages = list(csv.DictReader(f))
    with_regions = [p for p in pages if int(p["n_regions"]) > 0]
    assert with_regions and all(int(p["hole_px"]) > 0 for p in with_regions)
    assert all(int(p["pred_outside_maxdiff"]) == 0 for p in pages)  # the export puts the original pixels back

    telea, _ = _run(rp, tmp_path)  # same pages, masks, detector, OCR and device: the pair must be accepted
    summary = rpg.compare([telea, out], tmp_path / "cmp", n_boot=50)
    assert [r["name"] for r in summary["runs"]] == ["telea_real", "c4_real"]
    assert (tmp_path / "cmp" / "comparisons.csv").is_file()


@needs_clone
@pytest.mark.parametrize("pin, reason", [(PLACEHOLDER, "must be 64 hex characters"),  # config format
                                         ("0" * 64, "does not match the config's pin")])  # file differs
def test_real_pages_refuses_a_bad_pin_before_writing(roots, tmp_path, tiny_export, pin, reason):  # noqa: F811
    weights, _ = tiny_export
    out = tmp_path / "c4_real"
    with pytest.raises(ValueError, match=reason):
        _run_lama(_rp(roots, tmp_path), out, _lama_icfg(weights, pin))
    assert not out.exists()
