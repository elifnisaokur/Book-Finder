"""Point (single-pixel) intensity transformations  s = T(r)   (W4-W6).

Each output pixel depends only on the input pixel at the same location, so all
of these can be implemented as a 256-entry look-up table (LUT): we compute T(r)
once for r = 0..255 and then index the table with the image. This is exactly
what cv2.LUT does and is far cheaper than evaluating T per pixel.
"""

from __future__ import annotations

import numpy as np

from .color import to_uint8

L = 256


def apply_lut(img: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Map every pixel r to lut[r]. img must be uint8."""
    assert img.dtype == np.uint8 and lut.shape == (L,)
    return lut[img]


def negative(img: np.ndarray) -> np.ndarray:
    """s = L - 1 - r. Used to turn light-on-dark spine text into dark-on-light."""
    r = np.arange(L, dtype=np.float64)
    return apply_lut(img, to_uint8(L - 1 - r))


def log_transform(img: np.ndarray) -> np.ndarray:
    """s = c log(1 + r), c chosen so that r = 255 maps to s = 255.

    Expands dark values and compresses bright ones.
    """
    r = np.arange(L, dtype=np.float64)
    c = (L - 1) / np.log(L)
    return apply_lut(img, to_uint8(c * np.log1p(r)))


def gamma_transform(img: np.ndarray, gamma: float, c: float = 1.0) -> np.ndarray:
    """Power law s = c r^gamma on intensities normalised to [0, 1].

    gamma < 1 brightens dark images, gamma > 1 darkens washed-out ones.
    """
    r = np.arange(L, dtype=np.float64) / (L - 1)
    return apply_lut(img, to_uint8(c * np.power(r, gamma) * (L - 1)))


def contrast_stretch(img: np.ndarray, low_pct: float = 1.0, high_pct: float = 99.0) -> np.ndarray:
    """Piecewise-linear contrast stretching.

    The input range [a, b] (given by percentiles, so that a few outlier pixels
    do not dominate) is mapped linearly onto [0, L-1]; values outside are
    clipped:     s = (r - a) * (L-1) / (b - a)
    """
    a, b = np.percentile(img, [low_pct, high_pct])
    if b <= a:
        return img.copy()
    r = np.arange(L, dtype=np.float64)
    return apply_lut(img, to_uint8((r - a) * (L - 1) / (b - a)))
