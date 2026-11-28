"""Color -> gray-level conversion.

A color image has three channels; most of our processing works on a single
intensity image f(x, y) in [0, L-1] with L = 256 (8 bits per pixel, W3).
"""

from __future__ import annotations

import numpy as np

# ITU-R BT.601 luma weights. The eye is most sensitive to green, least to blue,
# so a plain average (R+G+B)/3 would give perceptually wrong gray levels.
W_R, W_G, W_B = 0.299, 0.587, 0.114


def to_uint8(img: np.ndarray) -> np.ndarray:
    """Round and clip a float image to the 8-bit range [0, 255]."""
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def bgr_to_gray(img: np.ndarray) -> np.ndarray:
    """Y = 0.299 R + 0.587 G + 0.114 B.

    OpenCV loads images in B, G, R channel order, hence the name.
    A 2-D input is returned unchanged.
    """
    if img.ndim == 2:
        return img
    b = img[..., 0].astype(np.float64)
    g = img[..., 1].astype(np.float64)
    r = img[..., 2].astype(np.float64)
    return to_uint8(W_R * r + W_G * g + W_B * b)
