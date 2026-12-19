"""Stage 4 - text enhancement before OCR.

Steps (each saved as an intermediate image so it can be shown in the demo):

  1. median 3x3          removes impulse noise / JPEG speckles, keeps edges (W8-9)
  2. contrast            CLAHE (local histogram equalization, default),
                         global equalization or contrast stretching (W5-7)
  3. unsharp masking     g = f + k (f - G_sigma * f) sharpens stroke edges (W8-9)
  4. Otsu threshold      automatic global threshold from the histogram
  5. polarity            Tesseract expects dark text on a light background. The
                         background dominates the strip border, so if the border
                         is mostly dark we apply the negative s = L-1-r (W4).
  6. padding             a white margin helps Tesseract's layout analysis.
"""

from __future__ import annotations

import numpy as np

from ..config import Config
from ..ip import intensity


def _border_bright_fraction(binary: np.ndarray, t: int = 3) -> float:
    ring = np.concatenate([binary[:t].ravel(), binary[-t:].ravel(),
                           binary[:, :t].ravel(), binary[:, -t:].ravel()])
    return float((ring > 0).mean())


def enhance_for_ocr(img: np.ndarray, cfg: Config, ops, pad: int = 12) -> dict:
    st = {"a_input": img}
    f = ops.median(img, 3)
    st["b_median"] = f

    if cfg.enhancement == "clahe":
        f = ops.clahe(f, cfg.clahe_tiles, cfg.clahe_clip)
    elif cfg.enhancement == "equalize":
        f = ops.equalize(f)
    elif cfg.enhancement == "stretch":
        f = intensity.contrast_stretch(f)
    st["c_contrast"] = f

    if cfg.unsharp_amount > 0:
        f = ops.unsharp(f, cfg.unsharp_sigma, cfg.unsharp_amount)
    st["d_sharpened"] = f

    k = ops.otsu(f)
    binary = np.where(f > k, 255, 0).astype(np.uint8)
    inverted = _border_bright_fraction(binary) < 0.5
    if inverted:
        f = intensity.negative(f)
        binary = 255 - binary
    st["e_binary"] = binary
    st["otsu_k"] = k
    st["inverted"] = inverted

    st["ocr_gray"] = np.pad(f, pad, constant_values=255)
    st["ocr_binary"] = np.pad(binary, pad, constant_values=255)
    # the opposite polarity, in case the background was judged wrongly (step 8 tries both)
    st["ocr_binary_flipped"] = np.pad(255 - binary, pad, constant_values=255)
    return st
