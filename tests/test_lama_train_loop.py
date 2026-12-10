"""CPU tests for the stage 2 training loop (lama_train/train.py, ckpt.py, bench.py) and losses.fake_hole_out.

Tiny G/D from upstream classes on hand-made 64x64 samples (no fonts, no Manga109, no weights). Skipped without the
third_party/lama clone. The --debug CLIs on the real *_debug splits run with RUN_SLOW=1.
Plan: plans/2026-12-10-stage2-debug-finetune.md (local), Part A step 7.
"""

import csv
import json
import os
import signal
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.data.synth.io import Sample, save_sample
from src.experiments.inpainting.lama_train import upstream as up

REPO = Path(__file__).resolve().parents[1]
needs_clone = pytest.mark.skipif(not (up.LAMA_DIR / "saicinpainting").is_dir(),
                                 reason="third_party/lama missing: python scripts/download_models.py --train")
pytestmark = needs_clone

TINY_G = dict(up.BIG_LAMA_GENERATOR, ngf=8, n_blocks=1, n_downsampling=2)
TINY_D = dict(input_nc=3, ndf=8, n_layers=2)
S = 64


def _tiny_split(root: Path, n: int = 4, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    for i in range(n):
        target = rng.integers(0, 256, (S, S, 3), dtype=np.uint8)
        mp = np.zeros((S, S), bool)
        mp[20:30, 24:28] = True
        mp[34:44, 30:34] = True
        inp = target.copy()
        inp[mp] = 0
        box = np.zeros_like(mp)
        box[16:48, 20:38] = True
        meta = {"background": ["screentone", "line_art", "dark_fill"][i % 3], "book": "Mock", "page": i}
        save_sample(root, Sample(f"Mock_{i:03d}_00", inp, target, mp, box, meta))
    (root / "config.yaml").write_text(yaml.safe_dump({"complete": True}))
    return root


@pytest.fixture(scope="module")
def splits(tmp_path_factory):
    base = tmp_path_factory.mktemp("splits")
    return _tiny_split(base / "train", 5, 0), _tiny_split(base / "val", 2, 1)


def _cfg(tmp_path, splits, **kw) -> dict:
    train, val = splits
    cfg = {
        "run_name": "t", "condition": "c3", "seed": 0,
        "data": {"train_root": str(train), "val_root": str(val), "val_limit": 1},
        "model": {"generator": TINY_G, "discriminator": TINY_D},
        "optim": {"effective_batch": 2, "micro_batch": 1, "grad_accum": 2, "lr_g": 1e-3, "lr_d": 1e-3},
        "max_steps": 4, "val_every": 1000, "log_every": 1, "num_workers": 0, "device": "cpu",
        "out_root": str(tmp_path / "res"), "ckpt_root": str(tmp_path / "ckpt"),
        "metrics": {"lpips_pretrained": False},
        "export": {"trace_size": [64, 64], "check_sizes": [[64, 64], [40, 56]]},
    }
    for k, v in kw.items():
        if k in ("optim", "data"):
            cfg[k] = {**cfg[k], **v}
        else:
            cfg[k] = v
    return cfg


def _run(cfg, **kw):
    from src.experiments.inpainting.lama_train.train import run
    return run(cfg, **kw)


def _equal_nested(a, b, path="") -> None:
    if torch.is_tensor(a):
        assert torch.equal(a, b), path
    elif isinstance(a, dict):
        assert set(a) == set(b), path
        for k in a:
            _equal_nested(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _equal_nested(x, y, f"{path}[{i}]")
    else:
        assert a == b, path


def _final(cfg) -> dict:
    found = sorted((Path(cfg["ckpt_root"]) / cfg["run_name"]).glob("final_*.pt"))
    assert len(found) == 1, found  # only the newest final is kept
    return torch.load(found[0], map_location="cpu", weights_only=True)  # also checks weights_only loading


def _rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------ resume equality

@pytest.mark.parametrize("micro,accum,workers", [(1, 2, 0), (2, 1, 0), (1, 2, 2)])
def test_resume_equals_straight_run(tmp_path, splits, micro, accum, workers):
    """4 steps straight = 2 + stop/save + resume 2, and = 2 (DONE) + raised max_steps + 2: every parameter,
    BN buffer, Adam state, scaler state and the cursor."""
    o = {"micro_batch": micro, "grad_accum": accum}
    a = _cfg(tmp_path, splits, run_name="straight", num_workers=workers, optim=o)
    assert _run(a)["status"] == "done"
    b = _cfg(tmp_path, splits, run_name="stopped", num_workers=workers, optim=o)
    r = _run(b, stop_check=lambda step: step == 2)
    assert r["status"] == "stopped" and r["step"] == 2
    assert _run(b)["status"] == "done"
    c = _cfg(tmp_path, splits, run_name="raised", num_workers=workers, optim=o, max_steps=2)
    assert _run(c)["step"] == 2
    c["max_steps"] = 4
    assert _run(c)["status"] == "done"
    fa, fb, fc = _final(a), _final(b), _final(c)
    for f in (fb, fc):
        assert f["step"] == fa["step"] == 4 and f["cursor"] == fa["cursor"]
        for k in ("generator", "discriminator", "opt_g", "opt_d", "scaler", "skips"):
            _equal_nested(fa[k], f[k], k)
    assert fa["cursor"] == [1, 3]  # 4 steps x effective 2 = 8 samples of 5 -> epoch 1, position 3


# ------------------------------------------------------------------ accumulation

def test_accumulation_steps_d_once_and_sees_one_d(tmp_path, splits, monkeypatch):
    from src.experiments.inpainting.lama_train import train as T
    cfg = T.resolve_config(_cfg(tmp_path, splits))
    G, losses, _ = T.build_models(cfg, "cpu")
    D = losses.discriminator
    opt_g = torch.optim.Adam(G.parameters(), lr=1e-3)
    opt_d = torch.optim.Adam(D.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    T.train_mode(G, losses, cfg)
    seen = []
    orig = losses.generator_loss
    monkeypatch.setattr(losses, "generator_loss",
                        lambda *a: (seen.append([p.detach().clone() for p in D.parameters()]), orig(*a))[1])
    steps = []
    orig_step = opt_d.step
    monkeypatch.setattr(opt_d, "step", lambda *a, **k: (steps.append(1), orig_step(*a, **k))[1])
    from src.experiments.inpainting.lama_train.data import StreamSampler, SynthTrainSet
    from torch.utils.data import DataLoader
    ds = SynthTrainSet(splits[0], "c3", 0)
    batches = iter(DataLoader(ds, batch_size=1, sampler=StreamSampler(len(ds), 0)))
    before = [p.detach().clone() for p in D.parameters()]
    T.train_step(G, losses, opt_g, opt_d, scaler, batches, cfg, "cpu")
    assert len(seen) == 2 and len(steps) == 1
    assert all(torch.equal(x, y) for x, y in zip(seen[0], seen[1]))  # same D for both micro-batches
    assert any(not torch.equal(x, p) for x, p in zip(before, D.parameters()))  # D stepped after them


def test_cursor_advances_by_effective_batch(tmp_path, splits):
    cfg = _cfg(tmp_path, splits, max_steps=3)
    _run(cfg)
    rows = _rows(Path(cfg["out_root"]) / "t" / "metrics.csv")
    assert [(int(r["epoch"]), int(r["position"])) for r in rows] == [(0, 2), (0, 4), (1, 1)]
    assert [int(r["images"]) for r in rows] == [2, 4, 6]


# ------------------------------------------------------------------ checkpoints and config

def test_rotation_part_files_and_latest(tmp_path):
    import os
    from src.experiments.inpainting.lama_train import ckpt as C
    d = tmp_path / "ck"
    for step in range(1, 5):
        C.save({"step": step}, d, step, keep=2)
    assert [s for s, _ in C.rolling(d)] == [3, 4]
    (d / "ckpt_00000009.pt.part").write_bytes(b"partial")  # a job killed mid-write: not a candidate
    state, path = C.latest(d)
    assert state["step"] == 4 and path.name == "ckpt_00000004.pt"
    C.save({"step": 6}, d, 6, final=True)
    assert C.latest(d)[1].name == "final_00000006.pt"
    C.save({"step": 6}, d, 6, keep=2)  # a rolling file of the same step: the final wins the tie
    assert C.latest(d)[1].name == "final_00000006.pt"
    C.save({"step": 7}, d, 7, keep=2)  # max_steps raised after final: the rolling checkpoint is newer
    for p in d.iterdir():  # equal (or copied) file times must not matter: the step decides
        os.utime(p, ns=(10**18, 10**18))
    assert C.latest(d)[0]["step"] == 7
    C.save({"step": 9}, d, 9, final=True)  # a new final replaces the old one
    assert [s for s, _ in C.finals(d)] == [9]
    (d / "ckpt_00000010.pt").write_bytes(b"corrupt")  # newest but unreadable: skipped with a warning
    assert C.latest(d)[0]["step"] == 9
    with pytest.raises(ValueError):
        C.save({"step": 1}, d, 1, keep=0)
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "ckpt_00000005.pt").write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="none loads"):  # never silently restart from step 0
        C.latest(bad)
    assert C.latest(tmp_path / "missing") is None


def test_done_marker_and_settings_hash(tmp_path, splits):
    cfg = _cfg(tmp_path, splits, max_steps=2)
    _run(cfg)
    metrics = Path(cfg["out_root"]) / "t" / "metrics.csv"
    n = len(_rows(metrics))
    assert _run(cfg)["status"] == "done" and len(_rows(metrics)) == n  # DONE >= max_steps: exits at once
    changed = _cfg(tmp_path, splits, max_steps=3, optim={"lr_g": 5e-4})
    with pytest.raises(ValueError, match="training settings differ"):
        _run(changed)
    ok = _cfg(tmp_path, splits, max_steps=3, val_every=7, log_every=3, stop_margin_min=1)  # operational only
    assert _run(ok)["step"] == 3


def test_config_checks():
    from src.experiments.inpainting.lama_train.train import resolve_config
    base = {"run_name": "x", "condition": "c3", "seed": 0, "data": {"train_root": "a"},
            "optim": {"effective_batch": 8, "micro_batch": 4, "grad_accum": 2, "lr_g": 1e-4, "lr_d": 1e-5}}
    base["data"]["val_root"] = "b"
    with pytest.raises(ValueError, match="effective_batch"):
        resolve_config({**base, "optim": {**base["optim"], "grad_accum": 1}})
    with pytest.raises(ValueError, match="unknown config keys"):
        resolve_config({**base, "lr": 1})
    with pytest.raises(ValueError, match="unknown optim keys"):
        resolve_config({**base, "optim": {**base["optim"], "momentum": 0.9}})
    with pytest.raises(ValueError, match="precision"):
        resolve_config({**base, "precision": "fp16"})
    with pytest.raises(ValueError, match="val_root"):
        resolve_config({**base, "data": {"train_root": "a"}})
    ok = {**base, "data": {"train_root": "a", "val_root": "b"}}
    assert resolve_config(ok)["optim"]["grad_clip"] == 1.0
    for k, v in (("val_every", 0), ("log_every", 0), ("keep_checkpoints", 0), ("max_steps", 0), ("val_every", True)):
        with pytest.raises(ValueError, match=k):
            resolve_config({**ok, k: v})


def test_train_configs_differ_only_in_condition_and_name():
    from src.experiments.inpainting.lama_train.train import resolve_config
    c3 = yaml.safe_load((REPO / "configs/inpainting/train_c3.yaml").read_text())
    c4 = yaml.safe_load((REPO / "configs/inpainting/train_c4.yaml").read_text())
    assert (c3["condition"], c4["condition"]) == ("c3", "c4")
    assert (c3["run_name"], c4["run_name"]) == ("train_c3", "train_c4")
    strip = lambda c: {k: v for k, v in c.items() if k not in ("condition", "run_name")}  # noqa: E731
    assert strip(c3) == strip(c4)
    r = resolve_config(c3)
    assert r["optim"]["effective_batch"] == 8
    assert r["losses"] == up_losses_from_release_config()


def up_losses_from_release_config() -> dict:
    """train_c3.yaml restates big-lama's loss values (E1-29); LossConfig is checked against the release config
    in test_lama_train.py, so equality with LossConfig() suffices here."""
    from src.experiments.inpainting.lama_train.losses import LossConfig
    return LossConfig().to_dict()


# ------------------------------------------------------------------ crash resume

def test_crash_resume_truncates_logs(tmp_path, splits):
    cfg = _cfg(tmp_path, splits, val_every=2, max_steps=4)
    r = _run(cfg, stop_check=lambda step: step == 2)
    out = Path(r["out_dir"])
    assert r["step"] == 2
    # a job that ran on to step 3 and died before its next checkpoint
    with open(out / "metrics.csv", "a", newline="") as f:
        f.write("3" + "," * 25 + "\n")
    with open(out / "val.csv", "a", newline="") as f:
        f.write("3,all,pixel,1,,,,,,\n")
    (out / "val" / "step_0000003").mkdir()
    assert _run(cfg)["status"] == "done"
    steps = [int(x["step"]) for x in _rows(out / "metrics.csv")]
    assert steps == [1, 2, 3, 4]
    vsteps = sorted({int(x["step"]) for x in _rows(out / "val.csv")})
    assert vsteps == [0, 2, 4]
    per_step = {s: sum(int(x["step"]) == s for x in _rows(out / "val.csv")) for s in vsteps}
    assert len(set(per_step.values())) == 1  # each val step written exactly once
    assert sorted(p.name for p in (out / "val").iterdir()) == ["step_0000000", "step_0000002", "step_0000004"]


def test_fresh_run_refuses_foreign_results_without_checkpoint(tmp_path, splits):
    cfg = _cfg(tmp_path, splits, max_steps=1)
    out = Path(cfg["out_root"]) / "t"
    out.mkdir(parents=True)
    (out / "notes.txt").write_text("someone's file")
    with pytest.raises(FileExistsError):
        _run(cfg)
    with pytest.raises(FileExistsError, match="no config.yaml"):
        _run(cfg, overwrite=True)


# ------------------------------------------------------------------ BN modes

def test_bn_modes_frozen_vs_train_and_survive_val(tmp_path, splits):
    from src.experiments.inpainting.lama_train import train as T
    for mode in ("frozen", "train"):
        cfg = T.resolve_config(_cfg(tmp_path, splits, bn_g=mode, run_name=f"bn_{mode}"))
        G, losses, _ = T.build_models(cfg, "cpu")
        T.train_mode(G, losses, cfg)
        bns = [m for m in G.modules() if isinstance(m, torch.nn.BatchNorm2d)]
        assert bns and all(m.training == (mode == "train") for m in bns)
        stats = [m.running_mean.clone() for m in bns]
        weights = [m.weight.detach().clone() for m in bns]
        from src.experiments.inpainting.lama_train.data import StreamSampler, SynthTrainSet
        from torch.utils.data import DataLoader
        ds = SynthTrainSet(splits[0], "c3", 0)
        batches = iter(DataLoader(ds, batch_size=1, sampler=StreamSampler(len(ds), 0)))
        opt_g = torch.optim.Adam(G.parameters(), lr=1e-2)
        opt_d = torch.optim.Adam(losses.discriminator.parameters(), lr=1e-3)
        T.train_step(G, losses, opt_g, opt_d, torch.amp.GradScaler("cuda", enabled=False), batches, cfg, "cpu")
        same_stats = all(torch.equal(s, m.running_mean) for s, m in zip(stats, bns))
        assert same_stats == (mode == "frozen")
        assert any(not torch.equal(w, m.weight) for w, m in zip(weights, bns))  # affine weights train either way
        lp = __import__("src.eval.image_metrics", fromlist=["LPIPSBox"]).LPIPSBox(pretrained=False)
        T.run_val(G, cfg, 0, "cpu", lp, tmp_path / f"val_{mode}", {"name": "t"})
        assert G.training and all(m.training == (mode == "train") for m in bns)


# ------------------------------------------------------------------ stopping

def test_stop_on_past_job_end_time(tmp_path, splits, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_END_TIME", "1")  # 1970: past
    r = _run(_cfg(tmp_path, splits, max_steps=4))
    assert r["status"] == "stopped" and r["step"] == 1
    events = [json.loads(x) for x in (Path(r["out_dir"]) / "run_log.jsonl").read_text().splitlines()]
    assert events[-1]["event"] == "stop" and events[-1]["reason"] == "job end time"
    assert (Path(r["ckpt_dir"]) / "ckpt_00000001.pt").is_file()


@pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="no SIGUSR1 on this platform")
def test_stop_on_sigusr1(tmp_path, splits):
    def send(step):
        if step == 1:
            os.kill(os.getpid(), signal.SIGUSR1)
        return False
    before = signal.getsignal(signal.SIGUSR1)
    r = _run(_cfg(tmp_path, splits, max_steps=4), stop_check=send)
    assert r["status"] == "stopped" and r["step"] == 2
    events = [json.loads(x) for x in (Path(r["out_dir"]) / "run_log.jsonl").read_text().splitlines()]
    assert events[-1]["reason"] == "SIGUSR1"
    assert signal.getsignal(signal.SIGUSR1) == before  # handler restored


# ------------------------------------------------------------------ NaN guard

def test_non_finite_g_loss_stops_before_any_step(tmp_path, splits, monkeypatch):
    from src.experiments.inpainting.lama_train import train as T
    cfg = T.resolve_config(_cfg(tmp_path, splits))
    G, losses, _ = T.build_models(cfg, "cpu")
    T.train_mode(G, losses, cfg)
    monkeypatch.setattr(losses, "generator_loss", lambda *a: (torch.tensor(float("nan"), requires_grad=True), {}))
    from src.experiments.inpainting.lama_train.data import StreamSampler, SynthTrainSet
    from torch.utils.data import DataLoader
    ds = SynthTrainSet(splits[0], "c3", 0)
    batches = iter(DataLoader(ds, batch_size=1, sampler=StreamSampler(len(ds), 0)))
    before = [p.detach().clone() for p in G.parameters()]
    with pytest.raises(T.NonFiniteLoss):
        T.train_step(G, losses, torch.optim.Adam(G.parameters()), torch.optim.Adam(losses.discriminator.parameters()),
                     torch.amp.GradScaler("cuda", enabled=False), batches, cfg, "cpu")
    assert all(torch.equal(b, p) for b, p in zip(before, G.parameters()))


# ------------------------------------------------------------------ val equals run_eval

def test_val_equals_run_eval_and_compare_accepts_checks(tmp_path, splits):
    from src.experiments.inpainting import compare, run_eval
    cfg = _cfg(tmp_path, splits, max_steps=2, val_every=1, data={"val_limit": None})
    r = _run(cfg)
    out = Path(r["out_dir"])
    exp = r["export"]
    weights = exp["weights"] if Path(exp["weights"]).is_absolute() else str(REPO / exp["weights"])
    ev = tmp_path / "run_eval"
    run_eval.run({"data": {"root": cfg["data"]["val_root"]}, "seed": 0, "device": "cpu",
                  "inpainter": {"name": "lama", "weights": weights, "sha256": exp["sha256"]},
                  "metrics": {"lpips_pretrained": False}, "save_outputs": False}, ev)
    ours = {(x["sample_id"], x["inference_mask"]): x for x in _rows(out / "val" / "step_0000002" / "per_sample.csv")}
    theirs = {(x["sample_id"], x["inference_mask"]): x for x in _rows(ev / "per_sample.csv")}
    assert set(ours) == set(theirs) and len(ours) == 2 * 3
    # Same uint8 outputs => same pixel metrics. LPIPS is left out here only because the test's random-weight LPIPS
    # (pretrained=False, no download) draws new weights per instance; real runs load the fixed pretrained network.
    for k, a in ours.items():
        for col in ("eval_px", "hole_px", "mae", "mse", "ssim", "pred_outside_maxdiff", "book", "page", "background"):
            assert a[col] == theirs[k][col], (k, col)
    compare.compare([out / "val" / "step_0000000", out / "val" / "step_0000002"], tmp_path / "cmp", n_boot=50)
    assert (tmp_path / "cmp" / "comparisons.csv").is_file()


# ------------------------------------------------------------------ fake_hole_out

def test_fake_hole_out_nearest_and_empty_guard():
    from src.experiments.inpainting.lama_train.losses import LamaLosses, LossConfig
    pl, _ = up.build_resnet_pl(30.0, weights_root=None)
    losses = LamaLosses(up.build_discriminator(TINY_D), pl, LossConfig())
    fake_pred = torch.arange(32, dtype=torch.float32).reshape(2, 1, 4, 4)
    mask = torch.zeros(2, 1, 8, 8)
    mask[0, 0, 0:3, 0:3] = 1  # nearest 8 -> 4 samples rows/cols 0, 2, 4, 6: cells (0,0), (0,1), (1,0), (1,1)
    mask[1, 0, 1, 1] = 1      # a 1-px hole between the sample points: no cell
    out, empty = losses.fake_hole_out(fake_pred, mask)
    assert out[0].item() == pytest.approx((0 + 1 + 4 + 5) / 4)
    assert torch.isnan(out[1]) and empty == 1


# ------------------------------------------------------------------ CLIs on the real *_debug splits (slow)

def _slow_debug_data():
    if os.environ.get("RUN_SLOW") != "1":
        pytest.skip("set RUN_SLOW=1 to run the --debug CLIs on data/synth/*_debug")
    for p in ("data/synth/train_debug", "data/synth/val_debug"):
        if not (REPO / p).is_dir():
            pytest.skip(f"{p} missing")


def test_train_debug_cli_twice():
    _slow_debug_data()
    from src.experiments.inpainting.lama_train.train import main
    main(["--debug"])
    main(["--debug"])  # clears its own *_debug folders: no DONE left over
    done = REPO / "checkpoints" / "stage2_debug" / "train_c3_debug" / "DONE"
    assert json.loads(done.read_text())["step"] == 3


def test_bench_debug_cli():
    _slow_debug_data()
    from src.experiments.inpainting.lama_train.bench import main
    main(["--debug"])
    summary = json.loads((REPO / "results/inpainting/stage2_bench_debug/cpu/summary.json").read_text())
    assert summary["best_at_target_effective"]["fp32"]["img_per_s"] > 0
    assert summary["val_cost"]["seconds_per_full_check"] > 0


# ------------------------------------------------------------------ PR #24 review fixes

def _loader(splits):
    from src.experiments.inpainting.lama_train.data import StreamSampler, SynthTrainSet
    from torch.utils.data import DataLoader
    ds = SynthTrainSet(splits[0], "c3", 0)
    return iter(DataLoader(ds, batch_size=1, sampler=StreamSampler(len(ds), 0)))


@pytest.mark.parametrize("which", ["g", "d"])
def test_non_finite_gradient_with_finite_loss_stops_before_step(tmp_path, splits, which):
    """fp32: an inf gradient behind a finite loss raises before the optimizer writes NaN into the weights."""
    from src.experiments.inpainting.lama_train import train as T
    cfg = T.resolve_config(_cfg(tmp_path, splits))
    G, losses, _ = T.build_models(cfg, "cpu")
    T.train_mode(G, losses, cfg)
    net = G if which == "g" else losses.discriminator
    hooked = next(p for p in net.parameters() if p.requires_grad)
    hooked.register_hook(lambda g: g * float("inf"))
    before = [p.detach().clone() for p in net.parameters()]
    with pytest.raises(T.NonFiniteLoss, match="gradient norm"):
        T.train_step(G, losses, torch.optim.Adam(G.parameters()), torch.optim.Adam(losses.discriminator.parameters()),
                     torch.amp.GradScaler("cuda", enabled=False), _loader(splits), cfg, "cpu")
    assert all(torch.equal(b, p) for b, p in zip(before, net.parameters()))
    assert all(torch.isfinite(p).all() for p in net.parameters())


def test_skipped_steps_dont_poison_logs_and_count_once(tmp_path, splits, monkeypatch):
    """A step where G and D both skip (AMP overflow) counts once for the guard, and its inf/NaN values stay out of
    the log window's averages (simulated: the skip itself needs CUDA's GradScaler)."""
    from src.experiments.inpainting.lama_train import train as T
    orig = T.train_step
    calls = []

    def fake(*a, **k):
        m = orig(*a, **k)
        calls.append(m)
        if len(calls) == 2:
            m.update(g_skipped=True, d_skipped=True, grad_norm_g=float("nan"), gen_l1=float("inf"),
                     grad_norm_d=float("nan"))
        return m
    monkeypatch.setattr(T, "train_step", fake)
    cfg = _cfg(tmp_path, splits, max_steps=3, log_every=3, skip_guard={"warmup_steps": 3, "max_share": 0.4})
    assert T.run(cfg)["status"] == "done"  # 1 of 3 steps skipped = 33% < 40% (G + D counted apart would be 67%)
    row = _rows(Path(cfg["out_root"]) / "t" / "metrics.csv")[-1]
    assert (row["g_skips"], row["d_skips"]) == ("1", "1")
    import math
    assert math.isfinite(float(row["grad_norm_g"])) and math.isfinite(float(row["gen_l1"]))
    expect = (calls[0]["gen_l1"] + calls[2]["gen_l1"]) / 2
    assert float(row["gen_l1"]) == pytest.approx(expect)


def test_truncate_logs_handles_empty_and_cut_off_files(tmp_path):
    from src.experiments.inpainting.lama_train.train import METRIC_FIELDS, truncate_logs
    out = tmp_path / "run"
    out.mkdir()
    (out / "val.csv").write_text("")  # killed before the header
    lines = [",".join(METRIC_FIELDS)] + [",".join([str(s)] + ["1"] * (len(METRIC_FIELDS) - 1)) for s in (1, 2, 3)]
    (out / "metrics.csv").write_text("\n".join(lines) + "\n12,1,1")  # a row cut off mid-write ("12" of "1205")
    truncate_logs(out, 2)
    assert not (out / "val.csv").exists()
    assert [r["step"] for r in _rows(out / "metrics.csv")] == ["1", "2"]


def test_relative_paths_resolve_against_repo_not_cwd(tmp_path, splits, monkeypatch):
    from src.experiments.inpainting.lama_train import train as T
    import shutil as sh
    fake_repo = tmp_path / "repo"
    sh.copytree(splits[0], fake_repo / "data" / "train")
    sh.copytree(splits[1], fake_repo / "data" / "val")
    monkeypatch.setattr(T, "REPO", fake_repo)
    monkeypatch.setattr(up, "REPO", fake_repo)  # rel(): records hold repo-relative paths
    monkeypatch.chdir(tmp_path)  # not the (fake) repo
    cfg = _cfg(tmp_path, splits, max_steps=1, data={"train_root": "data/train", "val_root": "data/val"},
               out_root="res", ckpt_root="ckpt")
    r = T.run(cfg)
    assert r["status"] == "done" and Path(r["out_dir"]).is_relative_to(fake_repo)
    out = Path(r["out_dir"])
    # tracked records (PR B commits them): no absolute path, which on Explorer would name the user's folder
    assert json.loads((out / "val" / "step_0000000" / "summary.json").read_text())["out_dir"] == "res/t/val/step_0000000"
    assert yaml.safe_load((out / "val" / "step_0000000" / "config.yaml").read_text())["data"]["root"] == "data/val"
    assert json.loads((out / "export.json").read_text())["weights"] == "ckpt/t/export/t.pt"


def test_resnet_pl_fp32_override():
    import argparse
    from src.experiments.inpainting.lama_train.train import apply_overrides
    args = argparse.Namespace(gp_coef=None, val_limit=None, resnet_pl_fp32=True)
    assert apply_overrides({"losses": {}}, args)["losses"]["resnet_pl_fp32"] is True
    args.resnet_pl_fp32 = None
    assert "resnet_pl_fp32" not in apply_overrides({"losses": {}}, args)["losses"]


def test_stop_writes_a_log_row(tmp_path, splits):
    cfg = _cfg(tmp_path, splits, max_steps=6, log_every=5)
    r = _run(cfg, stop_check=lambda step: step == 2)
    assert r["status"] == "stopped"
    assert [x["step"] for x in _rows(Path(r["out_dir"]) / "metrics.csv")] == ["2"]  # not lost before the resume


def test_finished_results_kept_when_checkpoints_are_gone(tmp_path, splits):
    import shutil as sh
    cfg = _cfg(tmp_path, splits, max_steps=2)
    r = _run(cfg)
    sh.rmtree(r["ckpt_dir"])  # e.g. deleted to free course storage after export
    with pytest.raises(FileExistsError, match="wrote checkpoints or finished"):
        _run(cfg)
    assert (Path(r["out_dir"]) / "export.json").is_file()
    assert _run(cfg, overwrite=True)["status"] == "done"  # explicit
