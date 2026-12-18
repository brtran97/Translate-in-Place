"""Text removal (inpainting). Experiment 1 compares these backends."""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np


class Inpainter:
    """Interface: inpaint(img_rgb uint8 HxWx3, mask uint8 HxW, 255 = fill) -> img_rgb."""

    def inpaint(self, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class TeleaInpainter(Inpainter):
    """Classical baseline: OpenCV Telea (fast marching)."""

    def __init__(self, radius: int = 3):
        self.radius = radius

    def inpaint(self, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return cv2.inpaint(img, (mask > 127).astype(np.uint8) * 255, self.radius, cv2.INPAINT_TELEA)


class WhiteFillInpainter(Inpainter):
    """Trivial reference row for Exp. 1 (synthetic test set only): paint the hole white.

    Not a hypothesis condition. It shows what pixel metrics reward: on screentone a flat white
    fill beats Telea on MAE while looking wrong (docs/exp1_findings.md)."""

    def inpaint(self, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        out = img.copy()
        out[mask > 127] = 255
        return out


_IMAGE_ARG_NAMES = ("img", "image")


class LamaInpainter(Inpainter):
    """LaMa from a TorchScript export: big-lama (C1) or the community manga LaMa (C2, Sanster's file).

    Both files take forward(image, mask) and return the original pixels outside the hole
    (mask * G(x) + (1 - mask) * image). Sanster's outer wrapper calls an inner module with
    (mask, image); only the outer order matters here. The argument names are checked at load,
    so a checkpoint with another order fails here, not with silently bad output.
    Runs at native resolution: downscaling destroys screentone.
    """

    def __init__(self, weights: str | Path, device: str = "cpu"):
        import torch
        if not Path(weights).exists():
            raise FileNotFoundError(f"LaMa weights not found at {weights}. Run: python scripts/download_models.py "
                                    "(with --finetuned for our C3/C4 models)")
        self.device = device
        model = torch.jit.load(str(weights), map_location="cpu").eval()
        self.forward_args = forward_arg_names(model)
        if len(self.forward_args) != 2 or self.forward_args[0] not in _IMAGE_ARG_NAMES or self.forward_args[1] != "mask":
            raise ValueError(f"{weights}: expected a TorchScript forward(image, mask), found forward({', '.join(self.forward_args)}). "
                             "LamaInpainter passes (image, mask) by position.")
        self.model = model.to(device)

    def inpaint(self, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return lama_inpaint(self.model, img, mask, self.device)


def lama_inpaint(model, img: np.ndarray, mask: np.ndarray, device: str) -> np.ndarray:
    """LaMa pre/post-processing around any forward(img, mask) callable: binarize the mask (> 127), reflect-pad
    to a multiple of 8, run in [0, 1] floats, crop, round to uint8. Shared by LamaInpainter and the stage 2
    validation pass (lama_train/train.py), so both score a generator exactly the same way."""
    import torch
    if not (mask > 127).any():
        return img.copy()
    H, W = img.shape[:2]
    ph, pw = (-H) % 8, (-W) % 8  # the network needs sides divisible by 8
    img_p = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    mask_p = np.pad(mask, ((0, ph), (0, pw)), mode="reflect")
    img_t = torch.from_numpy(img_p).permute(2, 0, 1)[None].float().div(255).to(device)
    mask_t = (torch.from_numpy(mask_p) > 127).float()[None, None].to(device)
    with torch.no_grad():
        out = model(img_t, mask_t)
    out = out[0].permute(1, 2, 0).cpu().numpy()[:H, :W]
    return (out * 255).clip(0, 255).round().astype(np.uint8)


def forward_arg_names(model) -> list[str]:
    """Argument names of a TorchScript module's forward, without self."""
    return [a.name for a in model.forward.schema.arguments][1:]


_SHA256 = re.compile(r"[0-9a-f]{64}")


def check_sha256_pin(pin) -> str:
    """A config's sha256 pin, normalized: 64 hex characters, lower case. Anything else is a config error
    (YAML reads e.g. 0x1F as an int, so the type is checked too)."""
    s = str(pin).strip().lower() if isinstance(pin, str) else None
    if s is None or not _SHA256.fullmatch(s):
        raise ValueError(f"sha256 pin must be 64 hex characters (quote it in YAML), got {pin!r}")
    return s


def sha256_file(path: str | Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_inpainter(cfg: dict, device: str = "cpu") -> tuple[Inpainter, dict]:
    """Inpainter from a config block ({name: telea, radius}, {name: white_fill}, or
    {name: lama, weights, sha256?, caveat?}).

    Also returns a record for the run config. For LaMa it holds the checkpoint's SHA-256,
    which CLAUDE.md requires in every Exp. 1 run config, and the forward's argument names.
    If the config pins `sha256`, a file with another hash is refused before it is loaded.
    An optional `caveat` is copied into the record, so it reaches config.yaml and summary.json.
    """
    name = cfg["name"]
    if name == "telea":
        if "sha256" in cfg:
            raise ValueError("a sha256 pin applies to a weights file; Telea has none")
        radius = cfg.get("radius", 3)
        return TeleaInpainter(radius), {"name": name, "radius": radius}
    if name == "white_fill":
        if "sha256" in cfg:
            raise ValueError("a sha256 pin applies to a weights file; white_fill has none")
        return WhiteFillInpainter(), {"name": name, "role": "reference row, not a hypothesis condition"}
    if name == "lama":
        weights = cfg["weights"]
        if not Path(weights).exists():
            raise FileNotFoundError(f"LaMa weights not found at {weights}. Run: python scripts/download_models.py "
                                    "(with --finetuned for our C3/C4 models)")
        pinned = check_sha256_pin(cfg["sha256"]) if "sha256" in cfg else None
        digest = sha256_file(weights)  # checked before loading: an unverified file is never loaded
        if pinned is not None and pinned != digest:
            raise ValueError(f"{weights}: SHA-256 {digest} does not match the config's pin {pinned}")
        inpainter = LamaInpainter(weights, device=device)
        record = {"name": name, "weights": str(weights), "sha256": digest, "forward_args": inpainter.forward_args}
        if cfg.get("caveat"):
            record["caveat"] = cfg["caveat"]
        return inpainter, record
    raise ValueError(f"unknown inpainter {name!r}")
