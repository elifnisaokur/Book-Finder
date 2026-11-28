"""Histogram processing (W5-W7) and Otsu thresholding.

h(r_k) = n_k            number of pixels with intensity r_k
p(r_k) = n_k / (M N)    normalised histogram (an estimate of the PDF)
"""

from __future__ import annotations

import numpy as np

from .color import to_uint8

L = 256


def histogram(img: np.ndarray, levels: int = L) -> np.ndarray:
    """h(r_k) = n_k  for k = 0..levels-1."""
    return np.bincount(img.ravel(), minlength=levels)[:levels]


def equalization_lut(hist: np.ndarray) -> np.ndarray:
    """Discrete histogram equalization (Gonzalez & Woods eq. 3-15):

        s_k = T(r_k) = (L-1) * sum_{j=0..k} p_r(r_j)

    i.e. the transformation is the scaled cumulative distribution function.
    """
    levels = hist.shape[0]
    p = hist / hist.sum()
    cdf = np.cumsum(p)
    return to_uint8((levels - 1) * cdf)


def equalize(img: np.ndarray) -> np.ndarray:
    """Global histogram equalization."""
    return equalization_lut(histogram(img))[img]


def _clip_histogram(hist: np.ndarray, clip: float) -> np.ndarray:
    """Clip every bin at `clip` and spread the clipped excess uniformly.

    Limiting the slope of the CDF limits how strongly noise in flat regions is
    amplified -- this is the "contrast limited" part of CLAHE.
    """
    h = hist.astype(np.float64)
    excess = np.maximum(h - clip, 0).sum()
    h = np.minimum(h, clip)
    return h + excess / h.shape[0]


def clahe(img: np.ndarray, tiles: tuple[int, int] = (8, 8), clip_limit: float = 2.0) -> np.ndarray:
    """Contrast Limited Adaptive (local) Histogram Equalization.

    1. Split the image into tiles (rows x cols).
    2. For each tile, compute the histogram, clip it at
       clip_limit * (pixels per tile / L), and build an equalization LUT.
    3. To avoid visible block borders, the output of every pixel is the
       *bilinear interpolation* of the LUTs of the four nearest tile centres.

    Local equalization matters for book spines: one photo contains dark and
    bright spines next to each other, and a single global mapping cannot
    enhance both.
    """
    assert img.dtype == np.uint8 and img.ndim == 2
    H, W = img.shape
    ty, tx = tiles
    th, tw = int(np.ceil(H / ty)), int(np.ceil(W / tx))
    # pad (reflect) so that the image splits into whole tiles
    padded = np.pad(img, ((0, th * ty - H), (0, tw * tx - W)), mode="reflect")

    clip = max(clip_limit * th * tw / L, 1.0)
    luts = np.empty((ty, tx, L), dtype=np.float64)
    for i in range(ty):
        for j in range(tx):
            tile = padded[i * th:(i + 1) * th, j * tw:(j + 1) * tw]
            h = _clip_histogram(histogram(tile), clip)
            luts[i, j] = (L - 1) * np.cumsum(h) / h.sum()

    # fractional tile coordinates of every pixel relative to tile centres
    fy = (np.arange(H) + 0.5) / th - 0.5
    fx = (np.arange(W) + 0.5) / tw - 0.5
    fy = np.clip(fy, 0, ty - 1)
    fx = np.clip(fx, 0, tx - 1)
    y0 = np.floor(fy).astype(int); y1 = np.minimum(y0 + 1, ty - 1); wy = (fy - y0)[:, None]
    x0 = np.floor(fx).astype(int); x1 = np.minimum(x0 + 1, tx - 1); wx = (fx - x0)[None, :]

    Y0, Y1 = y0[:, None], y1[:, None]
    X0, X1 = x0[None, :], x1[None, :]
    v00 = luts[Y0, X0, img]
    v01 = luts[Y0, X1, img]
    v10 = luts[Y1, X0, img]
    v11 = luts[Y1, X1, img]
    out = (1 - wy) * ((1 - wx) * v00 + wx * v01) + wy * ((1 - wx) * v10 + wx * v11)
    return to_uint8(out)


def otsu_threshold(img: np.ndarray) -> int:
    """Otsu's method: choose k that maximises the between-class variance

        sigma_B^2(k) = [m_G * P1(k) - m(k)]^2 / (P1(k) * (1 - P1(k)))

    P1(k) = sum_{i<=k} p_i     probability of class 1 (pixels <= k)
    m(k)  = sum_{i<=k} i p_i   cumulative mean up to k
    m_G   = sum_i i p_i        global mean

    Everything is computed from the histogram, so the cost is O(MN + L).
    Returns k; pixels > k belong to the bright class.
    """
    p = histogram(img) / img.size
    P1 = np.cumsum(p)
    m = np.cumsum(np.arange(L) * p)
    mG = m[-1]
    denom = P1 * (1.0 - P1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b2 = np.where(denom > 0, (mG * P1 - m) ** 2 / denom, 0.0)
    return int(np.argmax(sigma_b2))


def threshold(img: np.ndarray, k: int) -> np.ndarray:
    """Binary image: 255 where img > k, else 0."""
    return np.where(img > k, 255, 0).astype(np.uint8)
