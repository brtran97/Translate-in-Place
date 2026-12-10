"""Upstream LaMa (advimman/lama, Apache-2.0) for stage 2: import shims, model builders, release checkpoint.

The code is the pinned clone in third_party/lama (`python scripts/download_models.py --train`), never vendored.
We import only modules, losses and the ADE20k encoder; not upstream's PL 1.2.9 / Hydra trainer.

Import shims (all scoped to the import, then undone):
- `pytorch_lightning`: saicinpainting/utils.py imports `seed_everything` at import time. Stub that raises if called.
- `kornia.geometry.transform.rotate`: imported by modules/spatial_transform.py for LearnableSpatialTransformWrapper,
  which big-lama doesn't use. Stub that raises if called.
- `models`: LaMa's ADE20k encoder lives in a top-level `models` package, and so does comic-text-detector's
  code. Any `models.*` already imported is stashed and put back after; LaMa's are dropped from sys.modules
  (the saicinpainting modules keep their own references).
- `signal.SIGUSR1`: saicinpainting/utils.py sets it to 1 (SIGHUP) on non-Linux systems. Restored.

The release checkpoint (`big-lama-with-discr/models/best.ckpt`, PL 1.2.9) pickles an omegaconf DictConfig,
so `weights_only=True` can't load it. `load_release` checks the SHA-256 pin first, then loads it with a restricted
unpickler: tensor rebuilds and plain containers only; omegaconf / pytorch_lightning / typing / __main__ objects become inert
placeholders, and anything else is refused.
"""

from __future__ import annotations

import contextlib
import os
import pickle
import signal
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[4]
LAMA_DIR = REPO / "third_party" / "lama"
LAMA_SHA = "786f5936b27fb3dacd2b1ad799e4de968ea697e7"  # same pin as scripts/download_models.py
RELEASE_CKPT = REPO / "checkpoints" / "big-lama-with-discr" / "models" / "best.ckpt"
RELEASE_SHA256 = "0806dc98a99c09561f5e45542ded1126a7ea9eeb91858a468d92c63a0054a550"
PL_WEIGHTS_ROOT = REPO / "checkpoints" / "lama_pl"  # ResNetPL's weights_path (ade20k/... below it)
BIG_LAMA_PT = REPO / "checkpoints" / "big-lama.pt"

# Restated from big-lama-with-discr/config.yaml (generator / discriminator / losses); a test checks them against it.
BIG_LAMA_GENERATOR = dict(
    input_nc=4, output_nc=3, ngf=64, n_downsampling=3, n_blocks=18, add_out_act="sigmoid",
    init_conv_kwargs=dict(ratio_gin=0, ratio_gout=0, enable_lfu=False),
    downsample_conv_kwargs=dict(ratio_gin=0, ratio_gout=0, enable_lfu=False),
    resnet_conv_kwargs=dict(ratio_gin=0.75, ratio_gout=0.75, enable_lfu=False),
)
BIG_LAMA_DISCRIMINATOR = dict(input_nc=3, ndf=64, n_layers=4)
RESNET_PL_ARCH = dict(arch_encoder="resnet50dilated", segmentation=True)


# ------------------------------------------------------------------ importing upstream

def rel(path: str | Path) -> str:
    """A path relative to the repo when it lies inside it (records stay valid on another machine).

    The lexical path is tried first, so a path through one of the repo's symlinks stays relative: on Explorer
    data/ and checkpoints/ link into the course folder (scripts/hpc/setup_env.sh), and in a worktree they link
    to the main checkout. Resolving them first would record an absolute path with the user's folder in it."""
    lexical = Path(os.path.abspath(path))
    resolved = lexical.resolve()
    for p in (lexical, resolved):
        if p.is_relative_to(REPO):
            return str(p.relative_to(REPO))
    return str(resolved)


def _raiser(name: str):
    def f(*args, **kwargs):
        raise RuntimeError(f"{name} is a stub (src/experiments/inpainting/lama_train/upstream.py); "
                           "big-lama's training path never calls it")
    return f


def _stub_modules() -> dict[str, types.ModuleType]:
    pl = types.ModuleType("pytorch_lightning")
    pl.seed_everything = _raiser("pytorch_lightning.seed_everything")
    kornia = types.ModuleType("kornia")
    geometry = types.ModuleType("kornia.geometry")
    transform = types.ModuleType("kornia.geometry.transform")
    transform.rotate = _raiser("kornia.geometry.transform.rotate")
    kornia.geometry, geometry.transform = geometry, transform
    return {"pytorch_lightning": pl, "kornia": kornia, "kornia.geometry": geometry,
            "kornia.geometry.transform": transform}


def _is_pkg(mod_name: str, pkg: str) -> bool:
    return mod_name == pkg or mod_name.startswith(pkg + ".")


@contextlib.contextmanager
def _import_window():
    """sys.path, sys.modules and signal state for importing upstream; all restored on exit."""
    if not (LAMA_DIR / "saicinpainting").is_dir():
        raise FileNotFoundError(f"LaMa code not found at {LAMA_DIR}. Run: python scripts/download_models.py --train")
    stubs = _stub_modules()
    shadowed = ("models", "pytorch_lightning", "kornia")
    stashed = {k: sys.modules.pop(k) for k in list(sys.modules) if any(_is_pkg(k, p) for p in shadowed)}
    sigusr1 = getattr(signal, "SIGUSR1", None)
    sys.modules.update(stubs)
    sys.path.insert(0, str(LAMA_DIR))
    try:
        yield
    finally:
        sys.path.remove(str(LAMA_DIR))
        for k in [k for k in sys.modules if any(_is_pkg(k, p) for p in shadowed)]:
            del sys.modules[k]
        sys.modules.update(stashed)
        if sigusr1 is not None:
            signal.SIGUSR1 = sigusr1
        elif hasattr(signal, "SIGUSR1"):  # Windows: upstream created it
            del signal.SIGUSR1


_UPSTREAM: types.SimpleNamespace | None = None


def upstream() -> types.SimpleNamespace:
    """The upstream classes and functions we use, imported once."""
    global _UPSTREAM
    if _UPSTREAM is None:
        with _import_window():
            from saicinpainting.training.modules import ffc, pix2pixhd
            from saicinpainting.training.losses import adversarial, feature_matching, perceptual
            from models.ade20k import base as ade20k_base, resnet as ade20k_resnet
        _UPSTREAM = types.SimpleNamespace(
            FFCResNetGenerator=ffc.FFCResNetGenerator, FourierUnit=ffc.FourierUnit,
            NLayerDiscriminator=pix2pixhd.NLayerDiscriminator,
            NonSaturatingWithR1=adversarial.NonSaturatingWithR1,
            masked_l1_loss=feature_matching.masked_l1_loss,
            feature_matching_loss=feature_matching.feature_matching_loss,
            ResNetPL=perceptual.ResNetPL,
            ResnetDilated=ade20k_base.ResnetDilated, resnet50=ade20k_resnet.resnet50,
        )
    return _UPSTREAM


# ------------------------------------------------------------------ models

def build_generator(kwargs: dict | None = None) -> nn.Module:
    return upstream().FFCResNetGenerator(**(kwargs or BIG_LAMA_GENERATOR))


def build_discriminator(kwargs: dict | None = None) -> nn.Module:
    return upstream().NLayerDiscriminator(**(kwargs or BIG_LAMA_DISCRIMINATOR))


class FrozenResNetPL(nn.Module):
    """Upstream ResNetPL (high-receptive-field perceptual loss) with frozen weights and a fixed BatchNorm mode.

    bn_mode "eval" (default; decided 2026-12-09, decision log E1-34): running statistics, whatever `.train()` a parent
    module calls.
    bn_mode "train": batch statistics, which is what big-lama's training actually used. Upstream calls
    `impl.eval()` only in __init__ and PL's `model.train()` undoes it: the release's encoder has
    num_batches_tracked = 1,150,000 (2 x 575,000 steps) and running stats that differ from the CSAIL file,
    while every learned weight equals it (checked 2026-12-09). In train mode pred and target are normalized by
    their own batch statistics, and the running stats keep drifting (they're buffers, saved with the model).
    """

    def __init__(self, pl: nn.Module, bn_mode: str = "eval"):
        super().__init__()
        if bn_mode not in ("eval", "train"):
            raise ValueError(f"bn_mode must be 'eval' or 'train', got {bn_mode!r}")
        self.pl = pl
        self.bn_mode = bn_mode
        for p in self.pl.parameters():
            p.requires_grad_(False)
        self.train(False)

    def train(self, mode: bool = True):
        """bn_mode "eval": always eval. bn_mode "train": follows the parent, so `.eval()` (validation) still
        freezes the running stats, as PL's `model.eval()` did upstream."""
        return super().train(mode and self.bn_mode == "train")

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.pl(pred, target)


def build_resnet_pl(weight: float, weights_root: Path | None = PL_WEIGHTS_ROOT,
                    release_state: dict | None = None, bn_mode: str = "eval") -> tuple[FrozenResNetPL, dict]:
    """ResNetPL with big-lama's encoder weights. Returns the module and a report for the run config.

    weights_root: folder holding ade20k/ade20k-resnet50dilated-ppm_deepsup/encoder_epoch_20.pth (upstream's path
      shape). Upstream loads it with strict=False, so the report lists missing and unexpected keys.
    release_state: the checkpoint's `loss_segm_pl.impl.*` tensors (prefix stripped), loaded strictly on top;
      the report says whether they equal the CSAIL file's (the learned weights do; the BN running stats don't,
      see FrozenResNetPL).
    Both None: random weights, no download (CPU tests only).
    """
    U = upstream()
    report: dict = {}
    if weights_root is not None:
        enc_path = Path(weights_root) / "ade20k" / "ade20k-resnet50dilated-ppm_deepsup" / "encoder_epoch_20.pth"
        if not enc_path.exists():
            raise FileNotFoundError(f"{enc_path} missing. Run: python scripts/download_models.py --train")
        pl = U.ResNetPL(weight=weight, weights_path=str(weights_root), **RESNET_PL_ARCH)
        file_state = torch.load(enc_path, map_location="cpu", weights_only=True)
        own = pl.impl.state_dict()
        report["encoder_file"] = rel(enc_path)
        report["file_missing_keys"] = sorted(set(own) - set(file_state))
        report["file_unexpected_keys"] = sorted(set(file_state) - set(own))
    else:
        file_state = None
        pl = U.ResNetPL.__new__(U.ResNetPL)
        nn.Module.__init__(pl)
        pl.impl = U.ResnetDilated(U.resnet50(pretrained=False), dilate_scale=8)
        pl.weight = weight
        report["encoder_file"] = None
    if release_state is not None:
        pl.impl.load_state_dict(release_state, strict=True)
        if file_state is not None:
            same = [k for k, v in release_state.items() if k in file_state and torch.equal(v, file_state[k])]
            report["release_equals_file"] = len(same) == len(release_state)
            report["release_tensors_equal_to_file"] = f"{len(same)}/{len(release_state)}"
    report["source"] = ("release checkpoint loss_segm_pl" if release_state is not None
                        else "CSAIL encoder file" if file_state is not None else "random (test)")
    report["bn_mode"] = bn_mode
    return FrozenResNetPL(pl, bn_mode), report


def fft_in_fp32(generator: nn.Module) -> int:
    """Run every FourierUnit (rfftn -> 1x1 conv + BN -> irfftn) in fp32 with autocast off. Training only.

    cuFFT half precision handles only power-of-two sizes, and spectral magnitudes can overflow fp16.
    Patches instances (not the class), so a freshly built generator, e.g. for export, is unpatched.
    Returns the number of units patched."""
    n = 0
    for m in generator.modules():
        if isinstance(m, upstream().FourierUnit) and not getattr(m, "_tip_fp32", False):
            orig = m.forward

            def forward(x, _orig=orig):
                with torch.autocast(device_type=x.device.type, enabled=False):
                    return _orig(x.float())

            m.forward = forward
            m._tip_fp32 = True
            n += 1
    return n


# ------------------------------------------------------------------ release checkpoint

class _Inert(dict):
    """Stand-in for a pickled config object: absorbs its arguments and state, runs nothing."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.args = args

    def __setstate__(self, state):
        self.state = state

    def append(self, item):
        self.setdefault("_items", []).append(item)

    def extend(self, items):
        self.setdefault("_items", []).extend(items)


_ALLOWED_GLOBALS = {
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_parameter"),
    ("collections", "OrderedDict"),
    ("collections", "defaultdict"),  # its factory is another global, so it passes through find_class too
    # plain containers and ints, under protocol 2's py2 module names too (pickle maps __builtin__.long to int)
    *((mod, name) for mod in ("builtins", "__builtin__")
      for name in ("dict", "list", "set", "tuple", "frozenset", "int")),
    ("__builtin__", "long"),
}
# The release pickles a DictConfig (with typing.Any metadata) and a PL ModelCheckpoint callback state.
_INERT_MODULES = ("omegaconf", "pytorch_lightning", "typing", "__main__")
_inert_classes: dict[tuple[str, str], type] = {}


class RestrictedUnpickler(pickle.Unpickler):
    """Allows tensor rebuilds and plain containers; omegaconf / pytorch_lightning / typing / __main__ become _Inert; refuses the rest.

    torch.load subclasses this and resolves `*Storage` names itself before calling find_class."""

    def find_class(self, module: str, name: str):
        if (module, name) in _ALLOWED_GLOBALS:
            return super().find_class(module, name)
        if any(_is_pkg(module, p) for p in _INERT_MODULES):
            key = (module, name)
            if key not in _inert_classes:
                _inert_classes[key] = type(name, (_Inert,), {"_pickled_as": f"{module}.{name}"})
            return _inert_classes[key]
        raise pickle.UnpicklingError(f"global {module}.{name} is not allowed in a checkpoint")


restricted_pickle = types.ModuleType("tip_restricted_pickle")
restricted_pickle.Unpickler = RestrictedUnpickler
restricted_pickle.load = lambda f, **kw: RestrictedUnpickler(f, **kw).load()
restricted_pickle.__name__ = "tip_restricted_pickle"


def restricted_load(path: str | Path):
    """torch.load through RestrictedUnpickler: nothing from the file is executed."""
    return torch.load(str(path), map_location="cpu", pickle_module=restricted_pickle, weights_only=False)


_RELEASE_PREFIXES = {"generator.": "generator", "discriminator.": "discriminator",
                     "loss_segm_pl.impl.": "resnet_pl"}
_IGNORED_PREFIXES = ("val_evaluator.", "test_evaluator.")


def load_release(path: str | Path = RELEASE_CKPT, sha256: str | None = RELEASE_SHA256) -> dict:
    """The big-lama-with-discr release split into generator / discriminator / resnet_pl state dicts, plus metadata.

    The SHA-256 is checked before anything is unpickled. Evaluator tensors are dropped; any other key is an error."""
    from src.pipeline.inpaint import sha256_file
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run: python scripts/download_models.py --train")
    digest = sha256_file(path)
    if sha256 is not None and digest != sha256:
        raise ValueError(f"{path}: SHA-256 {digest} does not match the pin {sha256}")
    ckpt = restricted_load(path)
    out = {name: {} for name in _RELEASE_PREFIXES.values()}
    ignored = 0
    for k, v in ckpt["state_dict"].items():
        for prefix, name in _RELEASE_PREFIXES.items():
            if k.startswith(prefix):
                out[name][k[len(prefix):]] = v
                break
        else:
            if not k.startswith(_IGNORED_PREFIXES):
                raise KeyError(f"unexpected key {k!r} in {path}")
            ignored += 1
    out["meta"] = {"path": rel(path), "sha256": digest, "epoch": ckpt.get("epoch"),
                   "global_step": ckpt.get("global_step"),
                   "pytorch_lightning_version": ckpt.get("pytorch-lightning_version"),
                   "optimizer_states": len(ckpt.get("optimizer_states") or []),
                   "ignored_evaluator_tensors": ignored,
                   **{f"n_{name}": len(out[name]) for name in _RELEASE_PREFIXES.values()}}
    return out
