"""Spatial filtering (W8-W9).

Linear spatial filtering of an M x N image f with an m x n kernel w
(m = 2a+1, n = 2b+1) -- the formula on the lecture slides -- is *correlation*:

    g(x, y) = sum_{s=-a..a} sum_{t=-b..b} w(s, t) f(x+s, y+t)

Convolution is the same with the kernel rotated by 180 degrees. For symmetric
kernels (box, Gaussian, Laplacian) both are identical; for Sobel they differ in
sign. cv2.filter2D also computes correlation.

Implementation note: instead of four nested loops (x, y, s, t) we loop only
over the m*n kernel positions and add a *shifted copy of the whole image*
weighted by w(s, t). This is the formula above read term by term, and it is
vectorised by NumPy, so it runs in O(MN * mn) with no Python per-pixel loop.
"""

from __future__ import annotations

import numpy as np

from .color import to_uint8

# Border handling: how f(x+s, y+t) is defined outside the image.
#   "reflect101": ...c b | a b c d | c b...  (OpenCV default, BORDER_REFLECT_101)
#   "reflect"   : ...b a | a b c d | d c...  (BORDER_REFLECT)
#   "replicate" : ...a a | a b c d | d d...  (BORDER_REPLICATE)
#   "zero"      : ...0 0 | a b c d | 0 0...  (BORDER_CONSTANT)
_NP_PAD_MODE = {"reflect101": "reflect", "reflect": "symmetric",
                "replicate": "edge", "zero": "constant"}


def pad(img: np.ndarray, ph: int, pw: int, border: str = "reflect101") -> np.ndarray:
    return np.pad(img, ((ph, ph), (pw, pw)), mode=_NP_PAD_MODE[border])


def correlate2d(img: np.ndarray, kernel: np.ndarray, border: str = "reflect101") -> np.ndarray:
    """g = w (correlation) f, returned as float64 (no clipping)."""
    kernel = np.asarray(kernel, dtype=np.float64)
    m, n = kernel.shape
    assert m % 2 == 1 and n % 2 == 1, "kernel sides must be odd"
    a, b = m // 2, n // 2
    f = pad(img.astype(np.float64), a, b, border)
    H, W = img.shape
    g = np.zeros((H, W), dtype=np.float64)
    for s in range(m):
        for t in range(n):
            w = kernel[s, t]
            if w != 0.0:
                g += w * f[s:s + H, t:t + W]
    return g


def convolve2d(img: np.ndarray, kernel: np.ndarray, border: str = "reflect101") -> np.ndarray:
    """True convolution: correlation with the kernel rotated by 180 degrees."""
    return correlate2d(img, np.asarray(kernel)[::-1, ::-1], border)


def separable_filter(img: np.ndarray, kx: np.ndarray, ky: np.ndarray,
                     border: str = "reflect101") -> np.ndarray:
    """Apply a separable kernel w = ky * kx^T as two 1-D passes.

    Cost per pixel drops from m*n to m+n multiplications (25 -> 10 for 5x5),
    which is why Gaussian and box filters are always implemented this way.
    """
    tmp = correlate2d(img, np.asarray(kx, dtype=np.float64)[None, :], border)
    return correlate2d(tmp, np.asarray(ky, dtype=np.float64)[:, None], border)


# --------------------------------------------------------------------------
# Smoothing filters
# --------------------------------------------------------------------------

def box_kernel(m: int, n: int | None = None) -> np.ndarray:
    n = m if n is None else n
    return np.full((m, n), 1.0 / (m * n))


def box_filter(img: np.ndarray, m: int, n: int | None = None, border: str = "reflect101") -> np.ndarray:
    """Averaging (box) filter, float output."""
    n = m if n is None else n
    return separable_filter(img, np.full(n, 1.0 / n), np.full(m, 1.0 / m), border)


def gaussian_kernel1d(ksize: int, sigma: float) -> np.ndarray:
    """Samples of G(x) = exp(-x^2 / (2 sigma^2)), normalised to sum 1.

    If sigma <= 0 it is derived from ksize with OpenCV's rule so the two
    backends agree: sigma = 0.3 ((ksize-1)/2 - 1) + 0.8
    """
    if sigma <= 0:
        sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8
    x = np.arange(ksize) - (ksize - 1) / 2.0
    k = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return k / k.sum()


def gaussian_kernel2d(ksize: int, sigma: float) -> np.ndarray:
    k = gaussian_kernel1d(ksize, sigma)
    return np.outer(k, k)


def gaussian_blur(img: np.ndarray, ksize: int = 5, sigma: float = 1.0,
                  border: str = "reflect101") -> np.ndarray:
    """Gaussian smoothing; uint8 in -> uint8 out."""
    k = gaussian_kernel1d(ksize, sigma)
    return to_uint8(separable_filter(img, k, k, border))


def median_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Order-statistic (nonlinear) filter: centre pixel <- median of the window.

    Removes salt-and-pepper noise without blurring edges as much as averaging.
    Border handling: replicate (same as cv2.medianBlur).
    """
    from numpy.lib.stride_tricks import sliding_window_view
    r = ksize // 2
    f = pad(img, r, r, "replicate")
    windows = sliding_window_view(f, (ksize, ksize))      # (H, W, k, k) view, no copy
    return np.median(windows.reshape(*img.shape, -1), axis=-1).astype(img.dtype)


# --------------------------------------------------------------------------
# Sharpening filters
# --------------------------------------------------------------------------

# Discrete Laplacian  d2f/dx2 + d2f/dy2  (centre coefficient negative)
LAPLACIAN_4 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
LAPLACIAN_8 = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], dtype=np.float64)


def laplacian(img: np.ndarray, kernel: np.ndarray = LAPLACIAN_4) -> np.ndarray:
    return correlate2d(img, kernel)


def laplacian_sharpen(img: np.ndarray, kernel: np.ndarray = LAPLACIAN_4, c: float = -1.0) -> np.ndarray:
    """g = f + c * Laplacian(f); c = -1 because the centre coefficient is negative."""
    return to_uint8(img.astype(np.float64) + c * laplacian(img, kernel))


def unsharp_mask(img: np.ndarray, sigma: float = 1.5, amount: float = 1.0) -> np.ndarray:
    """Unsharp masking / high-boost filtering.

        mask = f - blur(f)          (the high-frequency detail)
        g    = f + k * mask         k = 1: unsharp masking, k > 1: high-boost
    """
    ksize = int(2 * np.ceil(3 * sigma) + 1)     # +-3 sigma covers 99.7 % of the Gaussian
    k1 = gaussian_kernel1d(ksize, sigma)
    f = img.astype(np.float64)
    blurred = separable_filter(f, k1, k1)
    return to_uint8(f + amount * (f - blurred))


# --------------------------------------------------------------------------
# First-order derivatives: the gradient
# --------------------------------------------------------------------------

# gx: derivative along the image columns (left -> right)
# gy: derivative along the image rows    (top  -> bottom)
# NOTE: Gonzalez & Woods call the row axis "x"; we use the computer-vision
# convention (x = column) so that our results match cv2.Sobel(dx=1, dy=0).
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = SOBEL_X.T.copy()


def sobel(img: np.ndarray, border: str = "reflect101") -> tuple[np.ndarray, np.ndarray]:
    """Return (gx, gy) as float64 using the 3x3 Sobel kernels (correlation)."""
    return correlate2d(img, SOBEL_X, border), correlate2d(img, SOBEL_Y, border)


def gradient_magnitude(gx: np.ndarray, gy: np.ndarray, norm: str = "l2") -> np.ndarray:
    """M(x,y) = sqrt(gx^2 + gy^2)  or the cheaper approximation |gx| + |gy|."""
    if norm == "l1":
        return np.abs(gx) + np.abs(gy)
    return np.hypot(gx, gy)


def gradient_orientation_deg(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """alpha(x,y) = atan2(gy, gx) in degrees; the edge itself is perpendicular."""
    return np.degrees(np.arctan2(gy, gx))


def gaussian_smooth_1d(signal: np.ndarray, sigma: float) -> np.ndarray:
    """1-D Gaussian smoothing (used on projection profiles)."""
    if sigma <= 0:
        return signal.astype(np.float64)
    ksize = int(2 * np.ceil(3 * sigma) + 1)
    k = gaussian_kernel1d(ksize, sigma)
    return correlate2d(signal.astype(np.float64)[None, :], k[None, :])[0]
