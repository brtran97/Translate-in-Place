"""Public-release plumbing: the pipeline's --inpainter/--mask/--dilate overrides and the C3/C4 Hub download
(scripts/download_models.py --finetuned). CPU only, no network: the Hub client is replaced by a stub."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from src.pipeline.run_pipeline import INPAINTER_PRESETS, apply_overrides, inpainter_preset, parse_args

REPO = Path(__file__).resolve().parents[1]


def _download_models():
    spec = importlib.util.spec_from_file_location("download_models", REPO / "scripts" / "download_models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cfg(name="baseline"):
    return yaml.safe_load((REPO / "configs" / "pipeline" / f"{name}.yaml").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ pipeline overrides

@pytest.mark.parametrize("name", sorted(INPAINTER_PRESETS))
def test_inpainter_presets_are_the_condition_configs(name):
    block = yaml.safe_load((REPO / INPAINTER_PRESETS[name]).read_text(encoding="utf-8"))["inpainter"]
    assert inpainter_preset(name) == {**block, "preset": name}


def test_big_lama_preset_equals_the_pipeline_default():
    block = inpainter_preset("big-lama")
    for config in ("baseline", "final"):
        assert _cfg(config)["inpainter"]["weights"] == block["weights"]


def test_unknown_inpainter_preset():
    with pytest.raises(ValueError, match="choose from"):
        inpainter_preset("c5")


def test_overrides_apply():
    cfg = apply_overrides(_cfg(), parse_args(["--inpainter", "c4", "--mask", "box", "--dilate", "0"]))
    assert cfg["inpainter"]["weights"] == "checkpoints/stage2/train_c4/export/train_c4.pt"
    assert len(cfg["inpainter"]["sha256"]) == 64
    assert (cfg["mask"]["mode"], cfg["mask"]["dilate"]) == ("box", 0)


def test_no_overrides_leave_the_config_alone():
    assert apply_overrides(_cfg(), parse_args([])) == _cfg()


def test_negative_dilation_refused():
    with pytest.raises(SystemExit):
        apply_overrides(_cfg(), parse_args(["--dilate", "-1"]))


def test_quality_needs_presets():
    with pytest.raises(SystemExit, match="final.yaml"):
        apply_overrides(_cfg("baseline"), parse_args(["--quality", "nllb"]))
    assert apply_overrides(_cfg("final"), parse_args(["--quality", "best"]))["translator"]["quality"] == "best"


# ------------------------------------------------------------------ Hub download of C3/C4

def test_finetuned_files_match_the_condition_configs():
    dm = _download_models()
    for group in dm.FINETUNED.values():
        for filename, dest, config in group:
            inp = yaml.safe_load((REPO / config).read_text(encoding="utf-8"))["inpainter"]
            assert inp["weights"] == dest
            assert dm.config_pin(config) == str(inp["sha256"]).lower() and len(dm.config_pin(config)) == 64
            assert filename.endswith(Path(dest).name)


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    """A Hub stub with one file per FINETUNED entry, its pin set to the stub file's SHA-256."""
    dm = _download_models()
    hub = tmp_path / "hub"
    pins = {}
    for group in dm.FINETUNED.values():
        for filename, _dest, config in group:
            f = hub / filename
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(filename.encode())
            pins[config] = hashlib.sha256(filename.encode()).hexdigest()
            f.with_suffix(".json").write_text(json.dumps({"sha256": pins[config]}))
    calls = []

    def hf_hub_download(repo_id, filename):
        calls.append(filename)
        return str(hub / filename)

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    monkeypatch.setattr(dm, "config_pin", lambda config: pins[config])
    monkeypatch.chdir(tmp_path)
    return dm, hub, calls


def test_fetch_finetuned_final(fake_hub):
    dm, _hub, calls = fake_hub
    dm.fetch_finetuned("final", repo_id="x/y")
    for _f, dest, _c in dm.FINETUNED["final"]:
        assert Path(dest).exists() and Path(dest[:-3] + ".json").exists()
    assert not any("step004000" in c for c in calls)
    calls.clear()
    dm.fetch_finetuned("final", repo_id="x/y")  # second run: everything present and matching, no Hub call at all
    assert calls == []


def test_complete_local_copy_needs_no_hub(fake_hub, monkeypatch):
    dm, _hub, _calls = fake_hub
    dm.fetch_finetuned("final", repo_id="x/y")
    import huggingface_hub

    def offline(repo_id, filename):
        raise OSError("offline")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", offline)
    dm.fetch_finetuned("final", repo_id="x/y")  # no exception: nothing to fetch


def test_gated_error_while_fetching_a_sidecar(fake_hub, monkeypatch):
    dm, hub, _calls = fake_hub
    dm.fetch_finetuned("final", repo_id="x/y")
    Path(dm.FINETUNED["final"][0][1][:-3] + ".json").unlink()   # weights present, sidecar missing
    import httpx
    import huggingface_hub
    from huggingface_hub.errors import GatedRepoError

    def refuse(repo_id, filename):
        raise GatedRepoError("401", response=httpx.Response(401, request=httpx.Request("GET", "https://hf.co")))

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", refuse)
    with pytest.raises(SystemExit, match="hf auth login"):
        dm.fetch_finetuned("final", repo_id="x/y")


def test_stale_local_file_is_replaced(fake_hub):
    dm, _hub, _calls = fake_hub
    dest = Path(dm.FINETUNED["final"][0][1])
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"stale")
    dm.fetch_finetuned("final", repo_id="x/y")
    assert dest.read_bytes() != b"stale"


def test_sidecar_pin_is_case_insensitive(tmp_path):
    dm = _download_models()
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"sha256": "AB" * 32}), encoding="utf-8")
    assert dm.sidecar_names(p, "ab" * 32) and not dm.sidecar_names(tmp_path / "missing.json", "ab" * 32)
    for bad in ('{"sha256": "ab', "[1, 2]", ""):          # truncated, not a dict, empty: treated as missing
        p.write_text(bad, encoding="utf-8")
        assert not dm.sidecar_names(p, "ab" * 32)


def test_corrupt_local_sidecar_is_fetched_again(fake_hub):
    dm, _hub, calls = fake_hub
    dm.fetch_finetuned("final", repo_id="x/y")
    side = Path(dm.FINETUNED["final"][0][1][:-3] + ".json")
    side.write_text('{"sha2', encoding="utf-8")
    calls.clear()
    dm.fetch_finetuned("final", repo_id="x/y")
    assert calls == [dm.FINETUNED["final"][0][0][:-3] + ".json"] and dm.sidecar_names(side, dm.config_pin(dm.FINETUNED["final"][0][2]))


def test_fetch_finetuned_all_adds_step4000(fake_hub):
    dm, _hub, _calls = fake_hub
    dm.fetch_finetuned("all", repo_id="x/y")
    for _f, dest, _c in dm.FINETUNED["step4000"]:
        assert Path(dest).exists()


def test_fetch_finetuned_refuses_a_wrong_file(fake_hub):
    dm, hub, _calls = fake_hub
    (hub / dm.FINETUNED["final"][0][0]).write_bytes(b"tampered")
    with pytest.raises(SystemExit, match="checksum mismatch"):
        dm.fetch_finetuned("final", repo_id="x/y")
    assert not Path(dm.FINETUNED["final"][0][1]).exists()


def test_fetch_finetuned_refuses_a_sidecar_with_another_pin(fake_hub):
    dm, hub, _calls = fake_hub
    (hub / dm.FINETUNED["final"][0][0]).with_suffix(".json").write_text(json.dumps({"sha256": "0" * 64}))
    with pytest.raises(SystemExit, match="another SHA-256"):
        dm.fetch_finetuned("final", repo_id="x/y")


def test_gated_repo_explains_what_to_do(fake_hub, monkeypatch):
    dm, _hub, _calls = fake_hub
    import huggingface_hub
    from huggingface_hub.errors import GatedRepoError

    import httpx

    def refuse(repo_id, filename):
        raise GatedRepoError("403 gated", response=httpx.Response(403, request=httpx.Request("GET", "https://hf.co")))

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", refuse)
    with pytest.raises(SystemExit, match="hf auth login"):
        dm.fetch_finetuned("final", repo_id="x/y")


# ------------------------------------------------------------------ example sheet (layout and selection only)

def test_crop_box_pads_and_clips():
    from src.pipeline.example_sheet import crop_box
    assert crop_box((100, 100, 200, 140), (1000, 800)) == (65, 65, 235, 175)   # pad 0.35 * 100 = 35
    assert crop_box((0, 0, 10, 10), (50, 50)) == (0, 0, 34, 34)                # min pad 24, clipped at 0


def _regions():
    from src.pipeline.types import TextRegion
    return [TextRegion((0, 0, 10, 10), order=0, text_ja="あ"), TextRegion((20, 0, 40, 30), order=1, text_ja="い"),
            TextRegion((50, 0, 60, 10), order=2, text_ja="う", is_sfx=True)]


def test_pick_region_auto_takes_the_largest_difference():
    import numpy as np

    from src.pipeline.example_sheet import MASKS, pick_region
    a = np.zeros((40, 64, 3), np.uint8)
    b = a.copy()
    b[0:10, 0:10] = 200          # region 0 differs most
    b[0:30, 20:40] = 10
    b[0:10, 50:60] = 255         # a sound effect is never picked
    outputs = {("x", MASKS[0][0]): a, ("y", MASKS[0][0]): b}
    r, rule = pick_region(_regions(), outputs, ["x", "y"], "auto")
    assert r.order == 0 and rule.startswith("auto")
    r, _ = pick_region(_regions(), outputs, ["x"], "auto")       # one inpainter: the largest region
    assert r.order == 1
    r, rule = pick_region(_regions(), outputs, ["x", "y"], "1")
    assert r.order == 1 and "by hand" in rule
    with pytest.raises(SystemExit):
        pick_region(_regions(), outputs, ["x", "y"], "2")          # the sound effect isn't a candidate


def test_compose_lays_out_every_panel():
    import numpy as np

    from src.pipeline.example_sheet import compose
    page = np.full((120, 80, 3), 255, np.uint8)
    crop = np.zeros((30, 20, 3), np.uint8)
    sheet = compose([("a", page), ("b", page), ("c", page)], [("m1", [crop] * 3), ("m2", [crop] * 3)], crop,
                    ["tight", "dil", "box"], "credit", "title", page_h=100, crop_h=40)
    assert sheet.mode == "RGB" and sheet.width > 3 * 66 and sheet.height > 100 + 2 * 40


@pytest.mark.parametrize("path, name, credit_start", [
    ("data/openmantra/images/rasetugari/ja/003.jpg", "rasetugari_003", "Page: OpenMantra dataset"),
    ("page.jpg", "page", "Page: page.jpg."),
    ("scans/ch1/p01.png", "p01", "Page: p01.png."),
])
def test_page_identity(path, name, credit_start):
    from src.pipeline.example_sheet import page_identity
    n, credit = page_identity(path)
    assert n == name and credit.startswith(credit_start)
    assert "rasetugari, page 003, CC BY-NC 4.0" in page_identity("data/openmantra/images/rasetugari/ja/003.jpg")[1]
    assert page_identity(path, "Courtesy of X")[1] == "Courtesy of X"

