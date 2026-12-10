"""Stage 2 training code (src/experiments/inpainting/lama_train/): three tiers.

1. No dependencies: the restricted unpickler, path records, download pins.
2. Needs the third_party/lama clone (`python scripts/download_models.py --train`), CPU, seconds: tiny random G/D
   from upstream classes, the import shims, export round trip, FFT fp32 patch, ResNetPL BN mode, gradient flow.
   Skipped only if the clone is missing.
3. RUN_SLOW=1 and the downloaded weights: the release checks (a)-(c) on a few crops, config restatement.
"""

import collections
import importlib.util
import json
import os
import pickle
import signal
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.experiments.inpainting.lama_train import upstream as up

REPO = Path(__file__).resolve().parents[1]
needs_clone = pytest.mark.skipif(not (up.LAMA_DIR / "saicinpainting").is_dir(),
                                 reason="third_party/lama missing: python scripts/download_models.py --train")


def _slow(*paths: Path):
    if os.environ.get("RUN_SLOW") != "1":
        pytest.skip("set RUN_SLOW=1 to run the release checkpoint checks")
    for p in paths:
        if not p.exists():
            pytest.skip(f"{p} missing: python scripts/download_models.py --train")


# ------------------------------------------------------------------ tier 1: no dependencies

def _fake_module(monkeypatch, name: str, cls_name: str) -> type:
    """A class that pickles as `name.cls_name` (e.g. omegaconf.dictconfig.DictConfig), without the package."""
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        monkeypatch.setitem(sys.modules, ".".join(parts[:i]), types.ModuleType(".".join(parts[:i])))
    cls = type(cls_name, (), {"__module__": name})
    cls.__qualname__ = cls_name
    setattr(sys.modules[name], cls_name, cls)
    return cls


def test_restricted_unpickler_loads_tensors_and_config_placeholders(tmp_path, monkeypatch):
    DictConfig = _fake_module(monkeypatch, "omegaconf.dictconfig", "DictConfig")
    cfg = DictConfig()
    cfg.content = {"losses": {"l1": 10}}
    path = tmp_path / "ckpt.pt"
    sd = collections.OrderedDict(w=torch.arange(6.0).reshape(2, 3), b=torch.tensor([1, 2]))
    torch.save({"state_dict": sd, "hyper_parameters": cfg, "callbacks": collections.defaultdict(list),
                "epoch": 3}, path)
    for k in ("omegaconf", "omegaconf.dictconfig"):
        monkeypatch.delitem(sys.modules, k)
    out = up.restricted_load(path)
    assert torch.equal(out["state_dict"]["w"], sd["w"]) and torch.equal(out["state_dict"]["b"], sd["b"])
    assert out["epoch"] == 3
    hp = out["hyper_parameters"]
    assert isinstance(hp, up._Inert) and hp._pickled_as == "omegaconf.dictconfig.DictConfig"
    assert "omegaconf" not in sys.modules  # nothing was imported to build it


class _Evil:
    def __reduce__(self):
        return (os.getcwd, ())


@pytest.mark.parametrize("payload", [_Evil(), types.SimpleNamespace(a=1), Path("x")])
def test_restricted_unpickler_refuses_other_globals(tmp_path, payload):
    path = tmp_path / "bad.pt"
    torch.save({"state_dict": {}, "extra": payload}, path)
    with pytest.raises(pickle.UnpicklingError, match="is not allowed"):
        up.restricted_load(path)


def test_load_release_checks_sha_before_unpickling(tmp_path, monkeypatch):
    path = tmp_path / "best.ckpt"
    torch.save({"state_dict": {}}, path)
    called = []
    monkeypatch.setattr(up, "restricted_load", lambda p: called.append(p))
    with pytest.raises(ValueError, match="does not match the pin"):
        up.load_release(path, sha256="0" * 64)
    assert not called


def test_load_release_splits_prefixes_and_rejects_unknown_keys(tmp_path):
    path = tmp_path / "best.ckpt"
    t = torch.zeros(1)
    torch.save({"state_dict": {"generator.model.1.w": t, "discriminator.model0.0.w": t,
                               "loss_segm_pl.impl.conv1.weight": t, "val_evaluator.x": t},
                "epoch": 23, "global_step": 575000}, path)
    rel = up.load_release(path, sha256=None)
    assert list(rel["generator"]) == ["model.1.w"] and list(rel["discriminator"]) == ["model0.0.w"]
    assert list(rel["resnet_pl"]) == ["conv1.weight"]
    assert rel["meta"]["ignored_evaluator_tensors"] == 1 and rel["meta"]["optimizer_states"] == 0
    torch.save({"state_dict": {"generator.w": t, "loss_resnet_pl.impl.w": t}}, path)
    with pytest.raises(KeyError, match="loss_resnet_pl"):
        up.load_release(path, sha256=None)


def _download_models():
    spec = importlib.util.spec_from_file_location("download_models", REPO / "scripts" / "download_models.py")
    dm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dm)
    return dm


def test_download_check_sha_and_crc(tmp_path):
    import hashlib
    import zlib
    dm = _download_models()
    f = tmp_path / "w.bin"
    f.write_bytes(b"weights")
    sha, crc = hashlib.sha256(b"weights").hexdigest(), zlib.crc32(b"weights")
    assert dm._check(f, sha, crc) is None and dm._check(f, None, None) is None
    assert "sha256" in dm._check(f, "0" * 64, crc)
    assert "crc32" in dm._check(f, sha, crc ^ 1)


def _git(where, *args):
    import subprocess
    return subprocess.run(["git", "-C", str(where), *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def upstream_repo(tmp_path):
    """A local repository standing in for advimman/lama: two commits, returns (path, first sha, second sha)."""
    src = tmp_path / "src_repo"
    src.mkdir()
    _git(src, "init", "-q")
    _git(src, "config", "user.email", "t@example.com")
    _git(src, "config", "user.name", "t")
    (src / "a.txt").write_text("1")
    _git(src, "add", "a.txt")
    _git(src, "commit", "-q", "-m", "one")
    first = _git(src, "rev-parse", "HEAD")
    (src / "a.txt").write_text("2")
    _git(src, "commit", "-q", "-am", "two")
    return src, first, _git(src, "rev-parse", "HEAD")


def test_clone_pinned(tmp_path, upstream_repo):
    dm = _download_models()
    src, first, second = upstream_repo
    dest = tmp_path / "third_party" / "lama"
    dm.clone_pinned(src.as_uri(), dest, first)  # an older commit, not the branch tip
    assert _git(dest, "rev-parse", "HEAD") == first and (dest / "a.txt").read_text() == "1"
    dm.clone_pinned(src.as_uri(), dest, first)  # existing folder: verified, not re-cloned
    with pytest.raises(SystemExit, match="expected"):
        dm.clone_pinned(src.as_uri(), dest, second)
    (dest / "a.txt").write_text("edited")
    with pytest.raises(SystemExit, match="local changes"):
        dm.clone_pinned(src.as_uri(), dest, first)


def test_clone_pinned_failed_fetch_leaves_nothing(tmp_path, upstream_repo):
    import subprocess
    dm = _download_models()
    src, _, _ = upstream_repo
    dest = tmp_path / "lama"
    with pytest.raises(subprocess.CalledProcessError):
        dm.clone_pinned(src.as_uri(), dest, "f" * 40)
    assert not dest.exists() and not dest.with_name("lama.part").exists()


def test_clone_pinned_refuses_folder_without_git(tmp_path):
    dm = _download_models()
    _git(tmp_path, "init", "-q")  # a parent repository, like Translate-in-Place itself
    dest = tmp_path / "third_party" / "lama"
    dest.mkdir(parents=True)
    with pytest.raises(SystemExit, match="not a git checkout"):
        dm.clone_pinned("unused", dest, "0" * 40)


def test_uint8_keys_cannot_overwrite_float_keys():
    from src.experiments.inpainting.lama_train.check_release import _uint8_compare
    a = np.zeros((4, 4, 3), np.uint8)
    keys = set(_uint8_compare(a, a, np.zeros((4, 4), bool)))
    assert not keys & {"max_abs_diff", "max_abs_diff_outside", "sample"}


def test_pins_match_download_script():
    dm = _download_models()
    assert dm.LAMA_SHA == up.LAMA_SHA
    pins = {Path(dest): sha for _, dest, sha, _ in dm.TRAIN_FILES}
    assert pins[up.RELEASE_CKPT.relative_to(REPO)] == up.RELEASE_SHA256
    enc = up.PL_WEIGHTS_ROOT / "ade20k" / "ade20k-resnet50dilated-ppm_deepsup" / "encoder_epoch_20.pth"
    assert enc.relative_to(REPO) in pins


def test_rel_paths():
    assert up.rel(REPO / "checkpoints" / "x.pt") == "checkpoints/x.pt"
    assert up.rel("/somewhere/else.pt") == "/somewhere/else.pt"


def test_rel_keeps_paths_through_repo_symlinks_relative(tmp_path, monkeypatch):
    """On Explorer checkpoints/ and data/ are symlinks into the course folder (and in a worktree, into the main
    checkout): records must say checkpoints/..., not the absolute target with the user's folder in it."""
    repo = (tmp_path / "repo").resolve()  # resolved: macOS's /var is a link to /private/var
    target = (tmp_path / "course" / "checkpoints").resolve()
    target.mkdir(parents=True)
    repo.mkdir()
    (repo / "checkpoints").symlink_to(target, target_is_directory=True)
    monkeypatch.setattr(up, "REPO", repo)
    assert up.rel(repo / "checkpoints" / "stage2" / "x.pt") == "checkpoints/stage2/x.pt"
    monkeypatch.chdir(repo)
    assert up.rel("checkpoints/x.pt") == "checkpoints/x.pt"
    assert up.rel(target / "x.pt") == str(target / "x.pt")  # outside the repo: absolute, as before
    (repo / "inside").mkdir()
    (tmp_path / "link_in").symlink_to(repo / "inside", target_is_directory=True)
    assert up.rel(tmp_path / "link_in" / "y.pt") == "inside/y.pt"  # a link from outside into the repo still counts


# ------------------------------------------------------------------ tier 2: needs the clone

TINY_G = dict(up.BIG_LAMA_GENERATOR, ngf=8, n_blocks=1, n_downsampling=2)
TINY_D = dict(input_nc=3, ndf=8, n_layers=2)


@needs_clone
def test_import_window_restores_state():
    sentinel = types.ModuleType("models")  # e.g. comic-text-detector's top-level package
    sys.modules["models"] = sentinel
    sigusr1 = getattr(signal, "SIGUSR1", None)
    before = {k: sys.modules.get(k) for k in ("pytorch_lightning", "kornia", "kornia.geometry.transform")}
    try:
        with up._import_window():
            import models.ade20k  # noqa: F401  LaMa's, not the sentinel
            assert sys.modules["models"] is not sentinel
            with pytest.raises(RuntimeError, match="stub"):
                sys.modules["pytorch_lightning"].seed_everything(0)
            with pytest.raises(RuntimeError, match="stub"):
                sys.modules["kornia.geometry.transform"].rotate(None, None)
            signal.SIGUSR1 = 1  # what saicinpainting/utils.py does on non-Linux systems
        assert sys.modules["models"] is sentinel and "models.ade20k" not in sys.modules
        assert str(up.LAMA_DIR) not in sys.path
        assert getattr(signal, "SIGUSR1", None) == sigusr1
        assert {k: sys.modules.get(k) for k in before} == before  # stubs gone, real packages (if any) back
    finally:
        del sys.modules["models"]


@needs_clone
def test_upstream_import_leaves_metrics_importable():
    up.upstream()
    assert "models" not in sys.modules or not hasattr(sys.modules["models"], "ade20k")
    import torchmetrics  # noqa: F401
    from src.eval.image_metrics import LPIPSBox  # noqa: F401


@needs_clone
def test_export_round_trip_two_sizes(tmp_path):
    from src.experiments.inpainting.lama_train.export import InpaintWrapper, export_generator
    from src.pipeline.inpaint import build_inpainter
    torch.manual_seed(0)
    gen = up.build_generator(TINY_G).eval()
    out = tmp_path / "tiny.pt"
    sidecar = export_generator(gen.state_dict(), out, generator_kwargs=TINY_G, source={"kind": "test", "step": 7},
                               trace_size=(64, 64), check_sizes=((64, 64), (40, 56)))
    on_disk = json.loads(out.with_suffix(".json").read_text())
    assert on_disk == sidecar and sidecar["source"] == {"kind": "test", "step": 7}
    for key in ("sha256", "git_sha", "torch", "generator_kwargs", "trace_checks"):
        assert key in sidecar
    inpainter, record = build_inpainter({"name": "lama", "weights": str(out), "sha256": sidecar["sha256"]})
    assert record["forward_args"] == ["img", "mask"]
    eager = InpaintWrapper(gen)
    rng = np.random.default_rng(0)
    for h, w in ((64, 64), (45, 70)):  # 45x70 is padded to 48x72 by LamaInpainter
        img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        mask = np.zeros((h, w), np.uint8)
        mask[10:30, 20:50] = 255
        got = inpainter.inpaint(img, mask)
        hole = mask > 127
        assert np.array_equal(got[~hole], img[~hole])
        ph, pw = (-h) % 8, (-w) % 8
        img_p = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        m_p = np.pad(mask, ((0, ph), (0, pw)), mode="reflect")
        with torch.no_grad():
            ref = eager(torch.from_numpy(img_p).permute(2, 0, 1)[None].float() / 255,
                        torch.from_numpy(m_p > 127).float()[None, None])
        ref = (ref[0].permute(1, 2, 0).numpy()[:h, :w] * 255).clip(0, 255).round().astype(np.uint8)
        assert np.abs(got.astype(int) - ref.astype(int)).max() <= 1


@needs_clone
def test_export_debug_cli(capsys):
    from src.experiments.inpainting.lama_train import export
    export.main(["--debug"])
    printed = json.loads(capsys.readouterr().out)
    try:
        assert printed["build_inpainter"]["sha256"] == printed["sidecar"]["sha256"]
    finally:
        import shutil
        shutil.rmtree(Path(printed["build_inpainter"]["weights"]).parent, ignore_errors=True)


@needs_clone
def test_fft_fp32_patch():
    torch.manual_seed(0)
    gen = up.build_generator(TINY_G).eval()
    x = torch.rand(1, 4, 32, 32)
    with torch.no_grad():
        before = gen(x)
    n = up.fft_in_fp32(gen)
    assert n > 0 and up.fft_in_fp32(gen) == 0  # idempotent
    seen = []
    for m in gen.modules():
        if isinstance(m, up.upstream().FourierUnit):
            m.conv_layer.register_forward_hook(lambda mod, inp, out: seen.append(out.dtype))
    with torch.no_grad():
        assert torch.equal(gen(x), before)  # identity in fp32
        with torch.autocast("cpu", dtype=torch.bfloat16):
            gen(x)
    assert seen and all(d == torch.float32 for d in seen)
    assert not any(getattr(m, "_tip_fp32", False) for m in up.build_generator(TINY_G).modules())


@needs_clone
@pytest.mark.parametrize("bn_mode", ["eval", "train"])
def test_resnet_pl_frozen_and_bn_mode(bn_mode):
    pl, report = up.build_resnet_pl(30.0, weights_root=None, bn_mode=bn_mode)
    assert report["source"] == "random (test)" and report["bn_mode"] == bn_mode
    bns = [m for m in pl.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert bns and not any(m.training for m in bns)  # built in eval mode either way
    parent = torch.nn.ModuleDict({"pl": pl})
    parent.train()
    assert all(m.training == (bn_mode == "train") for m in bns)
    parent.eval()  # validation: running stats frozen in both modes
    assert not any(m.training for m in bns)
    assert not any(p.requires_grad for p in pl.parameters())
    with pytest.raises(ValueError):
        up.build_resnet_pl(30.0, weights_root=None, bn_mode="frozen")


def _tiny_losses(**cfg):
    from src.experiments.inpainting.lama_train.losses import LamaLosses, LossConfig
    torch.manual_seed(0)
    gen = up.build_generator(TINY_G).train()
    disc = up.build_discriminator(TINY_D).train()
    pl, _ = up.build_resnet_pl(30.0, weights_root=None)
    return gen, LamaLosses(disc, pl, LossConfig(**cfg))


def _c4_batch(n=2, size=64):
    g = torch.Generator().manual_seed(1)
    target = torch.rand(n, 3, size, size, generator=g)
    mask = torch.zeros(n, 1, size, size)
    mask[..., 16:40, 20:44] = 1
    halo = torch.zeros_like(mask)
    halo[..., 12:44, 16:48] = 1  # a ring of "text halo" just outside the hole
    inp = target + 0.2 * (halo - mask).clamp(min=0) * torch.rand(n, 3, size, size, generator=g)
    inp = inp + mask * 0.5  # text inside the hole
    return inp.clamp(0, 1), target, mask


@needs_clone
@pytest.mark.parametrize("channels_last", [False, True])
def test_gradient_flow_per_term(channels_last):
    from src.experiments.inpainting.lama_train.check_release import check_d
    gen, losses = _tiny_losses()
    inp, target, mask = _c4_batch()
    if channels_last:  # e.g. a batch built from HWC arrays with permute
        inp, target = (t.contiguous(memory_format=torch.channels_last) for t in (inp, target))
    out = check_d(gen, losses, inp, target, mask)
    assert out["input_differs_from_target_outside_hole"]
    assert out["checks"] == {k: True for k in out["checks"]}, out
    assert set(out["terms"]) == {"l1", "adv", "fm", "resnet_pl"}


@needs_clone
def test_hybrid_reference_and_generator_input():
    from src.experiments.inpainting.lama_train.losses import generator_input, hybrid_reference
    inp, target, mask = _c4_batch()
    ref = hybrid_reference(inp, target, mask)
    m = mask.bool().expand_as(ref)
    assert torch.equal(ref[m], target[m]) and torch.equal(ref[~m], inp[~m])
    x = generator_input(inp, mask)
    assert x.shape[1] == 4 and torch.equal(x[:, 3:], mask) and (x[:, :3][m] == 0).all()


@needs_clone
def test_c3_case_matches_upstream_composition():
    """input == target: our terms equal upstream's functions applied to (predicted, image) directly."""
    import torch.nn.functional as F
    gen, losses = _tiny_losses()
    _, img, mask = _c4_batch()
    U = up.upstream()
    predicted = gen(torch.cat([img * (1 - mask), mask], dim=1))
    ours = losses.generator_terms(predicted, img, mask)
    d = losses.discriminator
    real_pred, real_feats = d(img)
    fake_pred, fake_feats = d(predicted)
    assert torch.allclose(ours["l1"], U.masked_l1_loss(predicted, img, mask, 10, 0))
    assert torch.allclose(ours["adv"], F.softplus(-fake_pred).mean() * 10)
    assert torch.allclose(ours["fm"], U.feature_matching_loss(fake_feats, real_feats) * 100)
    assert torch.allclose(ours["resnet_pl"], losses.resnet_pl(predicted, img))


@needs_clone
def test_resnet_pl_weight_must_match_config():
    from src.experiments.inpainting.lama_train.losses import LamaLosses, LossConfig
    pl, _ = up.build_resnet_pl(1.0, weights_root=None)
    with pytest.raises(ValueError, match="weight"):
        LamaLosses(up.build_discriminator(TINY_D), pl, LossConfig())


@needs_clone
@pytest.mark.parametrize("resnet_pl_fp32", [False, True])
def test_precision_policy_under_autocast(resnet_pl_fp32):
    """E1-33: D runs in fp32 in the G step and the D step; ResNetPL follows autocast unless resnet_pl_fp32."""
    gen, losses = _tiny_losses(resnet_pl_fp32=resnet_pl_fp32)
    inp, target, mask = _c4_batch()
    d_dtypes, pl_dtypes = [], []
    first_d_conv = next(m for m in losses.discriminator.modules() if isinstance(m, torch.nn.Conv2d))
    first_d_conv.register_forward_hook(lambda m, i, o: d_dtypes.append(o.dtype))
    losses.resnet_pl.pl.impl.conv1.register_forward_hook(lambda m, i, o: pl_dtypes.append(o.dtype))
    from src.experiments.inpainting.lama_train.losses import generator_input, hybrid_reference
    ref = hybrid_reference(inp, target, mask)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        up.fft_in_fp32(gen)
        predicted = gen(generator_input(inp, mask))
        terms = losses.generator_terms(predicted, ref, mask)
        n_g = len(d_dtypes)
        d_terms = losses.discriminator_terms(predicted, ref, mask)
    assert n_g == 2 and len(d_dtypes) == 4  # D(real), D(fake) in each step
    assert all(d == torch.float32 for d in d_dtypes)
    assert pl_dtypes and all(d == (torch.float32 if resnet_pl_fp32 else torch.bfloat16) for d in pl_dtypes)
    assert all(v.dtype == torch.float32 and torch.isfinite(v) for v in terms.values())
    assert torch.isfinite(d_terms["total"]) and d_terms["r1"] > 0


# ------------------------------------------------------------------ tier 3: RUN_SLOW=1 and the weights

def _resolve(cfg: dict, value):
    """The few ${a.b.c} interpolations big-lama's config uses."""
    if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
        node = cfg
        for part in value[2:-1].split("."):
            node = node[part]
        return _resolve(cfg, node)
    if isinstance(value, dict):
        return {k: _resolve(cfg, v) for k, v in value.items()}
    return value


def test_constants_restate_release_config():
    path = REPO / "checkpoints" / "big-lama-with-discr" / "config.yaml"
    _slow(path)
    from src.experiments.inpainting.lama_train.losses import LossConfig
    cfg = yaml.safe_load(path.read_text())
    gen = _resolve(cfg, cfg["generator"])
    assert gen.pop("kind") == "ffc_resnet" and gen == up.BIG_LAMA_GENERATOR
    disc = dict(cfg["discriminator"])
    assert disc.pop("kind") == "pix2pixhd_nlayer" and disc == up.BIG_LAMA_DISCRIMINATOR
    L, lc = cfg["losses"], LossConfig()
    assert (L["l1"]["weight_known"], L["l1"]["weight_missing"]) == (lc.l1_weight_known, lc.l1_weight_missing)
    a = L["adversarial"]
    assert (a["kind"], a["weight"], a["gp_coef"], a["mask_as_fake_target"], a["allow_scale_mask"]) == \
        ("r1", lc.adversarial_weight, lc.gp_coef, lc.mask_as_fake_target, lc.allow_scale_mask)
    assert L["feature_matching"]["weight"] == lc.feature_matching_weight
    assert L["segm_pl"]["weight"] == lc.resnet_pl_weight and L["perceptual"]["weight"] == 0
    assert "resnet_pl" not in L  # the rename gotcha: upstream's trainer would read 0 here
    tm = cfg["training_model"]
    assert tm["kind"] == "default" and tm["concat_mask"] is True
    assert "image_to_discriminator" not in tm  # default 'predicted_image': losses see the raw prediction
    assert "pass_mask" not in L["feature_matching"]  # feature matching without a mask


def test_release_checks_a_b_c(tmp_path):
    from src.experiments.inpainting.lama_train import check_release as cr
    synth = REPO / "data" / "synth" / "test"
    _slow(up.RELEASE_CKPT, up.BIG_LAMA_PT, synth)
    release = up.load_release()
    assert release["meta"]["n_generator"] == 989 and release["meta"]["n_discriminator"] == 32
    assert cr.check_a(release["generator"])["pass"]
    crops = cr._test_crops(synth, 2, "pixel_dil5")
    assert cr.check_b(release["generator"], crops)["pass"]
    small = [(sid + "_crop", *cr._crop_around_mask(img, m, 248, 320)) for sid, img, m in crops[:1]]
    assert cr.check_c(release, {"512x512": crops[:1], "248x320": small}, tmp_path / "release.pt")["pass"]


def test_release_resnet_pl_learned_weights_equal_csail_file():
    enc = up.PL_WEIGHTS_ROOT / "ade20k" / "ade20k-resnet50dilated-ppm_deepsup" / "encoder_epoch_20.pth"
    _slow(up.RELEASE_CKPT, enc)
    release = up.load_release()
    _, report = up.build_resnet_pl(30.0, release_state=release["resnet_pl"])
    # conv weights and BN affine params equal; BN running stats drifted during big-lama's training
    assert report["release_tensors_equal_to_file"] == "165/330"
    assert all(k.endswith("num_batches_tracked") for k in report["file_missing_keys"])
    assert all("_tmp_running" in k for k in report["file_unexpected_keys"])
