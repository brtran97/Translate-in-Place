"""Image metrics for Experiment 1 (text removal), scored inside a fixed evaluation region.

Every method copies the original pixels back outside its inference mask, so methods differ only
near the hole. Full-crop scores would dilute that and let mask size leak into the score. So each
sample gets one evaluation region E, the same for every method and every inference mask
(decided 2026-12-03):

    E = mask_box ∪ dilate(mask_pixel, 5)

A tight inference mask scores the copied-back pixels in E too: they are exact where the input
already equals the clean target, and leftover text edges count as error.

- MAE, MSE, PSNR: RGB in [0, 255] over the pixels in E. Per-sample PSNR is None when MSE is 0 (an
  exact fill). Group PSNR is computed from the group's mean MSE (decided 2026-12-03), so exact fills
  still count and every condition averages over the same samples.
- SSIM: the SSIM map (Gaussian 11x11, sigma 1.5, Wang et al. 2004) averaged over E grown by the
  window radius (5 px), so the seam between fill and original counts.
- LPIPS (AlexNet): on E's bounding box, padded and enlarged to at least 64x64, clipped to the image.

MAE/PSNR and the outside-mask checks follow `masked_metrics` and the sanity checks in the
partner's scripts/run_baselines.py (PR #8).

Images are uint8 HxWx3 (HxW grey is repeated to 3 channels); masks and regions are boolean HxW.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from src.pipeline.masks import dilate

SSIM_WINDOW = 11
SSIM_SIGMA = 1.5
SSIM_RADIUS = SSIM_WINDOW // 2
_C1 = (0.01 * 255) ** 2
_C2 = (0.03 * 255) ** 2


def _rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return np.repeat(img[:, :, None], 3, axis=2)
    if img.ndim == 3 and img.shape[2] == 3:
        return img
    raise ValueError(f"expected HxW or HxWx3 image, got shape {img.shape}")


def _grow(region: np.ndarray, px: int) -> np.ndarray:
    return dilate(region.astype(np.uint8) * 255, px) > 0


def eval_region(mask_pixel: np.ndarray, mask_box: np.ndarray, dilate_px: int = 5) -> np.ndarray:
    """The fixed per-sample evaluation region E = mask_box ∪ dilate(mask_pixel, dilate_px)."""
    return mask_box.astype(bool) | _grow(mask_pixel.astype(bool), dilate_px)


def composite(pred: np.ndarray, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Keep `pred` inside the inference mask and the original image everywhere else."""
    m = mask.astype(bool)
    return np.where(m[:, :, None] if pred.ndim == 3 else m, pred, img)


def check_outside(a: np.ndarray, b: np.ndarray, region: np.ndarray, tol: float = 0, what: str = "images") -> None:
    """Raise if `a` and `b` differ by more than `tol` (max abs, per value) outside `region`."""
    if a.shape != b.shape:
        raise ValueError(f"{what}: shapes differ ({a.shape} vs {b.shape})")
    outside = ~region.astype(bool)
    if not outside.any():
        return
    diff = np.abs(a[outside].astype(np.int32) - b[outside].astype(np.int32))
    worst = int(diff.max())
    if worst > tol:
        n = int((diff.reshape(diff.shape[0], -1).max(axis=1) > tol).sum())
        raise ValueError(f"{what} differ outside the region: {n} px, max abs diff {worst} > tol {tol}")


def masked_mae_psnr(pred: np.ndarray, target: np.ndarray, region: np.ndarray) -> dict:
    """MAE and PSNR (dB) over the RGB values of the pixels in `region`."""
    r = region.astype(bool)
    if not r.any():
        raise ValueError("empty evaluation region")
    d = _rgb(pred)[r].astype(np.float64) - _rgb(target)[r]
    mse = float(np.mean(d ** 2))
    return {"mae": float(np.mean(np.abs(d))), "mse": mse, "psnr": psnr_from_mse(mse)}


def psnr_from_mse(mse: float) -> float | None:
    """PSNR in dB for 8-bit data; None when MSE is 0 (an exact fill)."""
    return 10 * math.log10(255 ** 2 / mse) if mse else None


def ssim_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-pixel SSIM (HxW float64), averaged over RGB channels. Data range 255."""
    x = _rgb(a).astype(np.float64)
    y = _rgb(b).astype(np.float64)

    def blur(z: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(z, (SSIM_WINDOW, SSIM_WINDOW), SSIM_SIGMA)

    mx, my = blur(x), blur(y)
    sxx = blur(x * x) - mx * mx
    syy = blur(y * y) - my * my
    sxy = blur(x * y) - mx * my
    s = ((2 * mx * my + _C1) * (2 * sxy + _C2)) / ((mx * mx + my * my + _C1) * (sxx + syy + _C2))
    return s.mean(axis=2)


def masked_ssim(pred: np.ndarray, target: np.ndarray, region: np.ndarray, ring_px: int = SSIM_RADIUS) -> float:
    """Mean SSIM over `region` grown by `ring_px` (default: the window radius)."""
    r = _grow(region.astype(bool), ring_px)
    return float(ssim_map(pred, target)[r].mean())


def lpips_box(region: np.ndarray, pad: int = 16, min_size: int = 64) -> tuple[int, int, int, int]:
    """(y0, y1, x0, x1): the region's bounding box, padded by `pad`, enlarged to at least
    `min_size` per side, and shifted/clipped to stay inside the image."""
    ys, xs = np.nonzero(region)
    if ys.size == 0:
        raise ValueError("empty evaluation region")
    H, W = region.shape

    def span(lo: int, hi: int, n: int) -> tuple[int, int]:
        lo, hi = lo - pad, hi + pad  # hi is exclusive
        if hi - lo < min_size:
            grow = min_size - (hi - lo)
            lo -= grow // 2
            hi += grow - grow // 2
        if lo < 0:
            hi, lo = hi - lo, 0
        if hi > n:
            lo, hi = max(0, lo - (hi - n)), n
        return lo, hi

    y0, y1 = span(int(ys.min()), int(ys.max()) + 1, H)
    x0, x1 = span(int(xs.min()), int(xs.max()) + 1, W)
    return y0, y1, x0, x1


class LPIPSBox:
    """LPIPS on the padded box around the evaluation region. The network loads on first use.

    pretrained=False gives a randomly initialized backbone (no download); use it only in tests.
    The real AlexNet backbone downloads once into TORCH_HOME (~230 MB).
    """

    def __init__(self, net: str = "alex", device: str = "cpu", pad: int = 16, min_size: int = 64,
                 pretrained: bool = True):
        self.net, self.device, self.pad, self.min_size, self.pretrained = net, device, pad, min_size, pretrained
        self._model = None

    def _load(self):
        if self._model is None:
            import lpips
            self._model = lpips.LPIPS(net=self.net, pnet_rand=not self.pretrained, verbose=False).eval().to(self.device)
        return self._model

    def __call__(self, pred: np.ndarray, target: np.ndarray, region: np.ndarray) -> float:
        import torch
        y0, y1, x0, x1 = lpips_box(region, self.pad, self.min_size)

        def tensor(img: np.ndarray):
            crop = np.ascontiguousarray(_rgb(img)[y0:y1, x0:x1])
            return torch.from_numpy(crop).permute(2, 0, 1)[None].float().div(255).to(self.device)

        model = self._load()
        with torch.no_grad():
            return float(model(tensor(pred), tensor(target), normalize=True).item())


def score(pred: np.ndarray, target: np.ndarray, region: np.ndarray, lpips_model: LPIPSBox | None = None,
          ssim_ring_px: int = SSIM_RADIUS) -> dict:
    """All per-sample metrics inside the evaluation region."""
    out = {"eval_px": int(region.sum()), **masked_mae_psnr(pred, target, region),
           "ssim": masked_ssim(pred, target, region, ssim_ring_px)}
    out["lpips"] = lpips_model(pred, target, region) if lpips_model is not None else None
    return out
