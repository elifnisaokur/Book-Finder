"""Stage 1 - preprocessing.

* color -> gray (W3)
* downscale to a fixed analysis height: detection does not need 12 MP, and a
  fixed size makes the pixel-based parameters (filter lengths, widths) behave
  the same for every photo. The full-resolution gray image is kept for OCR.
* anti-aliasing: before downsampling by a factor s < 1 we low-pass filter with
  a Gaussian, otherwise high frequencies (fine text, wood texture) alias into
  false patterns (sampling theorem, W3).
* noise reduction with a Gaussian (or median) filter (W8-9).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import Config


@dataclass
class Preprocessed:
    gray_full: np.ndarray        # full-resolution gray image (used for OCR)
    work: np.ndarray             # downscaled + denoised image (used for detection)
    work_color: np.ndarray       # downscaled color image (dominant-color cue)
    scale: float                 # work = scale * original coordinates
    stages: dict = field(default_factory=dict)


def preprocess(img_bgr: np.ndarray, cfg: Config, ops) -> Preprocessed:
    gray = ops.gray(img_bgr)
    H, W = gray.shape
    s = min(1.0, cfg.work_height / H)
    stages = {"01_gray": gray}

    def shrink(channel):
        if s >= 1.0:
            return channel
        # sigma grows with the reduction factor; ~0.5 px at the *output* grid
        sigma_aa = 0.5 / s
        k = int(2 * np.ceil(3 * sigma_aa) + 1)
        blurred = ops.gaussian_blur(channel, k, sigma_aa)
        return ops.resize(blurred, max(1, round(W * s)), max(1, round(H * s)))

    small = shrink(gray)
    color = img_bgr if img_bgr.ndim == 3 else np.dstack([img_bgr] * 3)
    small_color = np.dstack([shrink(np.ascontiguousarray(color[..., c])) for c in range(3)])
    stages["02_resized"] = small

    if cfg.denoise == "gaussian":
        work = ops.gaussian_blur(small, cfg.gaussian_ksize, cfg.gaussian_sigma)
    elif cfg.denoise == "median":
        work = ops.median(small, cfg.median_ksize)
    else:
        work = small
    stages["03_denoised"] = work
    return Preprocessed(gray_full=gray, work=work, work_color=small_color, scale=s, stages=stages)
