"""Text removal (inpainting). Experiment 1 compares these backends."""

from __future__ import annotations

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


class LamaInpainter(Inpainter):
    """Pretrained big-lama (TorchScript export). Runs at native resolution: downscaling destroys screentone."""

    def __init__(self, weights: str | Path, device: str = "cpu"):
        import torch
        if not Path(weights).exists():
            raise FileNotFoundError(f"LaMa weights not found at {weights}. Run: python scripts/download_models.py")
        self._torch = torch
        self.device = device
        self.model = torch.jit.load(str(weights), map_location="cpu").eval().to(device)

    def inpaint(self, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        torch = self._torch
        if not (mask > 127).any():
            return img.copy()
        H, W = img.shape[:2]
        ph, pw = (-H) % 8, (-W) % 8  # the network needs sides divisible by 8
        img_p = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        mask_p = np.pad(mask, ((0, ph), (0, pw)), mode="reflect")
        img_t = torch.from_numpy(img_p).permute(2, 0, 1)[None].float().div(255).to(self.device)
        mask_t = (torch.from_numpy(mask_p) > 127).float()[None, None].to(self.device)
        with torch.no_grad():
            out = self.model(img_t, mask_t)
        out = out[0].permute(1, 2, 0).cpu().numpy()[:H, :W]
        return (out * 255).clip(0, 255).round().astype(np.uint8)
