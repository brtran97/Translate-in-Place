"""OCR with manga-ocr: one crop per detected region."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image

from src.pipeline.types import TextRegion


class OCR:
    """Interface: read(img_rgb, regions) fills region.text_ja in place."""

    def read(self, img: np.ndarray, regions: Sequence[TextRegion]) -> None:
        raise NotImplementedError


class MangaOCR(OCR):
    def __init__(self, model: str = "kha-white/manga-ocr-base", device: str = "cpu", pad: int = 4):
        from manga_ocr import MangaOcr
        # manga-ocr picks cuda/mps on its own unless forced onto the CPU.
        self._mocr = MangaOcr(pretrained_model_name_or_path=model, force_cpu=(device == "cpu"))
        self.pad = pad

    def read(self, img: np.ndarray, regions: Sequence[TextRegion]) -> None:
        pil = Image.fromarray(img)
        H, W = img.shape[:2]
        for r in regions:
            x0, y0, x1, y1 = r.bbox
            crop = pil.crop((max(0, x0 - self.pad), max(0, y0 - self.pad), min(W, x1 + self.pad), min(H, y1 + self.pad)))
            r.text_ja = self._mocr(crop)
