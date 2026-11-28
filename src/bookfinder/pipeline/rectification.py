"""Stage 3 - geometric rectification of each spine.

Every spine is described by a quadrilateral in the ORIGINAL image. We compute
the projective transform (homography, 4 point pairs -> 8x8 linear system) that
maps it onto an upright rectangle and warp the full-resolution gray image with
inverse mapping + bilinear interpolation (W4).

Why from the original and not from the deskewed work image? Each warp
interpolates and therefore blurs a little; going original -> rectified in a
single step resamples only once, and we keep the full resolution for OCR.

In version 1 the quadrilaterals are rotated rectangles (global deskew), so the
homography reduces to a rotation + scaling. The same code already handles
general quadrilaterals (perspective / leaning books) for version 2.

Spine text runs along the spine, i.e. vertically. Tesseract expects horizontal
lines, so the strip is rotated by +90 or -90 degrees. Which one is correct
depends on the publisher (top-to-bottom is common for English books,
bottom-to-top for many Turkish/European ones), so both are produced and the
OCR stage keeps the more confident one. np.rot90 only permutes indices, so it
introduces no interpolation error.
"""

from __future__ import annotations

import numpy as np

from ..config import Config
from ..ip import geometry


def rectify_spine(gray_full: np.ndarray, quad: np.ndarray, cfg: Config, ops,
                  max_text_px: int = 200, max_len_px: int = 2400) -> np.ndarray:
    tl, tr, br, bl = np.asarray(quad, float)
    width = 0.5 * (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl))
    height = 0.5 * (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr))

    # scale so that the spine width (= text line height after rotation) lies in
    # a range where Tesseract works well
    k = 1.0
    if width < cfg.min_text_height_px:
        k = cfg.min_text_height_px / width
    elif width > max_text_px:
        k = max_text_px / width
    k = min(k, max_len_px / max(height, 1))
    out_w, out_h = max(8, int(round(width * k))), max(8, int(round(height * k)))

    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], float)
    Hm = geometry.homography_from_points(quad, dst)
    return ops.warp(gray_full, Hm, (out_w, out_h), border_value=0)


def reading_orientations(strip: np.ndarray) -> dict[str, np.ndarray]:
    """Upright strip -> the two horizontal reading orientations."""
    return {"cw": np.rot90(strip, k=-1).copy(),     # text written top -> bottom
            "ccw": np.rot90(strip, k=1).copy()}     # text written bottom -> top
