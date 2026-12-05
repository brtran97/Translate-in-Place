"""Background type of an image region: white / screentone / line_art / dark_fill.

Used twice in Exp. 1:
  - the synthetic generator labels the art under a planned text block (src/data/synth/)
  - the background count (stage 1, step 3) labels the surroundings of real text regions, with
    the text pixels left out through `valid`

Hand-tuned rules on grayscale features. The features are returned with the label so they can be
saved and the thresholds revisited. The rules are checked in order:
  dark_fill   (mean < dark_mean or dark share > dark_frac) and edge share < dark_edge_frac
              (dense dark hatching or foliage is texture, not fill) and tone_frac < dark_tone_max
              (dark screentone keeps a gray blurred level)
  white       near-white share > white_frac and edge share < white_edge_frac
  screentone  share of pixels that are gray after a small box blur (tone_frac) > tone_frac,
              and that gray is even (tone_rough < tone_rough_max). Dot patterns blur to flat
              gray; dense line art also blurs to gray, but an uneven one. tone_rough is the mean
              |blurred - its 21 px local mean| over the gray pixels.
  line_art    everything else
The spectral peak (periodic_peak) is recorded but not used: line art with regular hatching
scored as high as screentone on the first real crops.
Tuned against 100 hand-labeled Manga109 train regions (src/data/background_check.py,
2026-12-05): 60/74 agree with the first rules, 66/74 with tone_rough and dark_tone_max added
(26 skipped as unclear, 6 of them because real text was in the region). The gain holds for
tone_frac 0.5-0.6 and tone_rough_max 13-15. Remaining misses: sparse line art on white called
white, very faint tone called white, dark textured tone called dark_fill or line_art.
In the synthetic generator, `white` regions without a drawn bubble are rejected: the white
background type comes from drawn bubbles only (io.BACKGROUNDS calls it white_bubble).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

LABELS = ("white", "screentone", "line_art", "dark_fill")

DEFAULTS = {
    "dark_level": 80,          # gray below this counts as dark
    "white_level": 215,        # gray above this counts as near-white
    "dark_mean": 90,
    "dark_frac": 0.6,
    "dark_edge_frac": 0.2,
    "white_frac": 0.92,
    "white_edge_frac": 0.04,
    "tone_blur_px": 7,         # box blur that turns dot patterns into flat gray
    "tone_lo": 50,
    "tone_hi": 235,
    "tone_frac": 0.6,
    "tone_rough_px": 21,       # local-mean window for tone_rough
    "tone_rough_max": 15.0,
    "dark_tone_max": 0.6,
    "min_valid_px": 256,
}


@dataclass
class BackgroundResult:
    label: str
    features: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"label": self.label, "features": self.features}


def _gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return img


def periodic_peak(gray: np.ndarray, valid: np.ndarray, min_period: float = 2.5, max_period: float = 12.0) -> float:
    """Ratio of the strongest spectral peak (periods min_period..max_period px) to the median
    magnitude in that band. Invalid pixels are filled with the valid mean. High for screentone."""
    g = gray.astype(np.float32)
    if valid is not None and not valid.all():
        g = np.where(valid, g, g[valid].mean())
    h, w = g.shape
    if min(h, w) < 16:
        return 0.0
    g = (g - g.mean()) * np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    mag = np.abs(np.fft.fftshift(np.fft.fft2(g)))
    fy = np.fft.fftshift(np.fft.fftfreq(h))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(w))[None, :]
    f = np.sqrt(fx ** 2 + fy ** 2)
    band = (f >= 1 / max_period) & (f <= 1 / min_period)
    if not band.any():
        return 0.0
    vals = mag[band]
    med = float(np.median(vals))
    return float(vals.max() / med) if med > 0 else 0.0


def _masked_blur(img: np.ndarray, weight: np.ndarray, k: int) -> np.ndarray:
    """Box blur of img that averages only where weight is 1 (normalized convolution)."""
    return cv2.blur(img * weight, (k, k)) / np.maximum(cv2.blur(weight, (k, k)), 1e-6)


def check_params(params: dict | None) -> dict:
    """DEFAULTS overridden by params; raises ValueError on an unknown key (a typo in a config)."""
    unknown = set(params or {}) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown classifier parameters {sorted(unknown)}")
    return {**DEFAULTS, **(params or {})}


_params = check_params


def features(img: np.ndarray, valid: np.ndarray | None = None, params: dict | None = None) -> dict:
    p = _params(params)
    g = _gray(img)
    if valid is None:
        valid = np.ones(g.shape, bool)
    valid = valid.astype(bool)
    n = int(valid.sum())
    v = g[valid].astype(np.float32)
    vf = valid.astype(np.float32)
    k = p["tone_blur_px"]
    # normalized box blurs: averages over valid pixels only, so masked-out text never leaks in
    gb = _masked_blur(g.astype(np.float32), vf, k)
    cover = cv2.blur(vf, (k, k))
    use = valid & (cover >= 0.5)  # at least half of the blur window is valid
    if use.sum() < p["min_valid_px"] // 4:
        use = valid
    tone = (gb[use] > p["tone_lo"]) & (gb[use] < p["tone_hi"])
    local = _masked_blur(gb, use.astype(np.float32), p["tone_rough_px"])
    dev = np.abs(gb - local)[use][tone]
    # Canny marks both sides of a stroke: skip valid pixels within 2 px of an invalid one
    edges = cv2.Canny(g, 60, 160) > 0
    inner = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    edge_px = inner if inner.sum() >= p["min_valid_px"] // 4 else valid
    return {
        "n_px": n,
        "mean": round(float(v.mean()), 2) if n else None,
        "dark_frac": round(float((v < p["dark_level"]).mean()), 4) if n else None,
        "white_frac": round(float((v > p["white_level"]).mean()), 4) if n else None,
        "edge_frac": round(float(edges[edge_px].mean()), 4) if n else None,
        "tone_frac": round(float(tone.mean()), 4) if tone.size else None,
        "tone_rough": round(float(dev.mean()), 2) if dev.size else 0.0,
        "periodic_peak": round(periodic_peak(g, valid), 2) if n else None,
    }


def classify(img: np.ndarray, valid: np.ndarray | None = None, params: dict | None = None) -> BackgroundResult:
    """Label an RGB or gray region; `valid` (bool, same HxW) marks the pixels to use."""
    p = _params(params)
    f = features(img, valid, p)
    if f["n_px"] < p["min_valid_px"]:
        raise ValueError(f"only {f['n_px']} valid pixels (need {p['min_valid_px']})")
    if (f["mean"] < p["dark_mean"] or f["dark_frac"] > p["dark_frac"]) and f["edge_frac"] < p["dark_edge_frac"] \
            and f["tone_frac"] < p["dark_tone_max"]:
        label = "dark_fill"
    elif f["white_frac"] > p["white_frac"] and f["edge_frac"] < p["white_edge_frac"]:
        label = "white"
    elif f["tone_frac"] > p["tone_frac"] and f["tone_rough"] < p["tone_rough_max"]:
        label = "screentone"
    else:
        label = "line_art"
    return BackgroundResult(label, f)
