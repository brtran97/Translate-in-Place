"""Text detection with comic-text-detector (cloned into third_party/, not vendored: GPL-3.0)."""

from __future__ import annotations

import importlib.machinery
import logging
import sys
import types
from pathlib import Path

import cv2
import numpy as np

from src.pipeline.types import TextRegion


class TextDetector:
    """Interface: detect(img_rgb) -> (regions, pixel_mask uint8 HxW with 255 = text)."""

    def detect(self, img: np.ndarray) -> tuple[list[TextRegion], np.ndarray]:
        raise NotImplementedError


def _apply_compat_shims() -> None:
    """comic-text-detector predates NumPy 2 and setuptools 81. Restore what it uses.

    - np.bool8 / np.int0 / np.float_ were removed in NumPy 2.
    - pkg_resources is no longer shipped with setuptools; it only needs parse_version.
    """
    for alias, real in {"bool8": np.bool_, "int0": np.intp, "float_": np.float64}.items():
        if not hasattr(np, alias):
            setattr(np, alias, real)
    try:
        import pkg_resources  # noqa: F401
    except ImportError:
        from packaging.version import parse as parse_version
        mod = types.ModuleType("pkg_resources")
        mod.__spec__ = importlib.machinery.ModuleSpec("pkg_resources", None)
        mod.parse_version = parse_version
        sys.modules["pkg_resources"] = mod


class ComicTextDetector(TextDetector):
    def __init__(self, weights: str | Path, repo_dir: str | Path = "third_party/comic-text-detector",
                 device: str = "cpu", input_size: int = 1024, conf_thresh: float = 0.4,
                 nms_thresh: float = 0.35):
        repo_dir = Path(repo_dir).resolve()
        if not (repo_dir / "inference.py").exists():
            raise FileNotFoundError(f"comic-text-detector not found at {repo_dir}. Run: python scripts/download_models.py")
        if not Path(weights).exists():
            raise FileNotFoundError(f"Detector weights not found at {weights}. Run: python scripts/download_models.py")
        _apply_compat_shims()
        if str(repo_dir) not in sys.path:
            sys.path.insert(0, str(repo_dir))
        from inference import TextDetector as _CTD  # type: ignore  # noqa: E402
        from utils.textmask import REFINEMASK_INPAINT  # type: ignore  # noqa: E402

        self._refine_mode = REFINEMASK_INPAINT

        def build(dev: str):
            return _CTD(str(weights), input_size=input_size, device=dev,
                        conf_thresh=conf_thresh, nms_thresh=nms_thresh, act="leaky")

        # The upstream code only distinguishes 'cuda' from CPU. Its CUDA path is old code, so
        # run one blank page through it and fall back to CPU (with a warning) if it fails.
        self.device = "cpu"
        if device == "cuda":
            try:
                self._model = build("cuda")
                self._model(np.full((256, 256, 3), 255, np.uint8), refine_mode=self._refine_mode)
                self.device = "cuda"
            except Exception as e:  # noqa: BLE001 - any failure here means "use CPU"
                # logging, not warnings: the upstream repo silences warnings on import.
                logging.getLogger(__name__).warning(
                    "comic-text-detector failed on CUDA (%s: %s); falling back to CPU", type(e).__name__, e)
        if self.device == "cpu":
            self._model = build("cpu")

    def detect(self, img: np.ndarray) -> tuple[list[TextRegion], np.ndarray]:
        regions, mask, _ = self.detect_with_raw(img)
        return regions, mask

    def detect_with_raw(self, img: np.ndarray) -> tuple[list[TextRegion], np.ndarray, np.ndarray]:
        """Like detect, plus the raw segmentation mask (uint8 0-255) before block filtering. The raw
        mask also marks text the detector doesn't group into blocks (stylized titles, handwriting)."""
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        mask_raw, mask_refined, blocks = self._model(bgr, refine_mode=self._refine_mode, keep_undetected_mask=False)
        regions = [
            TextRegion(
                bbox=tuple(int(v) for v in b.xyxy),
                vertical=bool(b.vertical),
                lines=[np.asarray(line).astype(int).tolist() for line in b.lines],
                language=str(b.language),
                font_size=float(b.font_size),
            )
            for b in blocks
        ]
        return regions, mask_refined.astype(np.uint8), np.asarray(mask_raw).astype(np.uint8)
