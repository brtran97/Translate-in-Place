"""CPU tests for the background classifier (src/data/background.py) on procedural patches."""

import numpy as np
import pytest

from src.data.background import classify, features
from src.data.mock_manga109 import _draw_screentone


def _rgb(g):
    return np.repeat(g[:, :, None], 3, 2)


def test_flat_white_and_black():
    assert classify(_rgb(np.full((96, 96), 252, np.uint8))).label == "white"
    assert classify(_rgb(np.full((96, 96), 10, np.uint8))).label == "dark_fill"


@pytest.mark.parametrize("period", [4, 6, 8])
def test_screentone(period):
    g = np.full((128, 128), 255, np.uint8)
    _draw_screentone(g, (0, 0, 128, 128), period=period)
    assert classify(_rgb(g)).label == "screentone"


def test_flat_gray_tone_counts_as_screentone():
    # scanned fine tone often comes out as flat gray
    assert classify(_rgb(np.full((96, 96), 140, np.uint8))).label == "screentone"


def test_line_art():
    g = np.full((128, 128), 255, np.uint8)
    for x in range(5, 128, 23):
        g[:, x:x + 2] = 0
    g[40:42, :] = 0
    assert classify(_rgb(g)).label == "line_art"


def test_dense_dark_hatching_is_not_dark_fill():
    g = np.full((128, 128), 20, np.uint8)
    g[:, ::4] = 255  # many edges
    assert classify(_rgb(g)).label != "dark_fill"


def test_valid_mask_excludes_pixels():
    g = np.full((96, 96), 252, np.uint8)
    g[30:60, 30:60] = 0  # "text" in the middle of a white region
    valid = np.ones_like(g, bool)
    valid[26:64, 26:64] = False
    assert classify(_rgb(g), valid).label == "white"
    assert features(_rgb(g), valid)["n_px"] == int(valid.sum())


def test_too_few_valid_pixels_raises():
    with pytest.raises(ValueError):
        classify(_rgb(np.full((10, 10), 255, np.uint8)))
