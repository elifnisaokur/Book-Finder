"""Geometric spatial transformations (W4).

A geometric transformation has two parts:
  1. a spatial transformation of coordinates, and
  2. intensity interpolation for the transformed pixel positions.

We always use *inverse mapping*: for every output pixel (u, v) we compute where
it comes from in the input, (x, y) = T^{-1}(u, v), and interpolate the input
there. Forward mapping would leave holes and overlaps in the output.

Coordinates: x = column, y = row, homogeneous [x, y, 1]^T.
"""

from __future__ import annotations

import numpy as np

from .color import to_uint8


# --------------------------------------------------------------------------
# Transformation matrices
# --------------------------------------------------------------------------

def rotation_matrix(angle_deg: float, center: tuple[float, float], scale: float = 1.0) -> np.ndarray:
    """2x3 affine matrix rotating by angle_deg about `center` (positive = counter-
    clockwise on screen, because the y axis points down). Same as
    cv2.getRotationMatrix2D.

        [ a  b  (1-a) cx - b cy ]      a = scale cos(theta)
        [-b  a  b cx + (1-a) cy ]      b = scale sin(theta)
    """
    t = np.radians(angle_deg)
    a, b = scale * np.cos(t), scale * np.sin(t)
    cx, cy = center
    return np.array([[a, b, (1 - a) * cx - b * cy],
                     [-b, a, b * cx + (1 - a) * cy]], dtype=np.float64)


def scale_matrix(sx: float, sy: float) -> np.ndarray:
    return np.array([[sx, 0, 0], [0, sy, 0]], dtype=np.float64)


def to_3x3(M: np.ndarray) -> np.ndarray:
    return M if M.shape == (3, 3) else np.vstack([M, [0, 0, 1]])


def invert_affine(M: np.ndarray) -> np.ndarray:
    return np.linalg.inv(to_3x3(M))[:2]


def apply_to_points(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Transform an (N, 2) array of (x, y) points with a 2x3 or 3x3 matrix."""
    pts = np.asarray(pts, dtype=np.float64)
    hom = np.hstack([pts, np.ones((len(pts), 1))]) @ to_3x3(M).T
    return hom[:, :2] / hom[:, 2:3]


def homography_from_points(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Projective transform H (3x3, h33 = 1) with dst ~ H src from 4 point pairs.

    Each correspondence (x, y) -> (u, v) gives two linear equations
        u = (h11 x + h12 y + h13) / (h31 x + h32 y + 1)
        v = (h21 x + h22 y + h23) / (h31 x + h32 y + 1)
    -> an 8x8 linear system A h = b   (same result as cv2.getPerspectiveTransform)
    """
    A, bvec = [], []
    for (x, y), (u, v) in zip(np.asarray(src, float), np.asarray(dst, float)):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); bvec.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); bvec.append(v)
    h = np.linalg.solve(np.array(A), np.array(bvec))
    return np.append(h, 1.0).reshape(3, 3)


# --------------------------------------------------------------------------
# Interpolation
# --------------------------------------------------------------------------

def _sample(img: np.ndarray, xs: np.ndarray, ys: np.ndarray, interpolation: str,
            border_value: float) -> np.ndarray:
    """Interpolate img at real-valued positions (xs, ys) (same shape arrays)."""
    H, W = img.shape[:2]
    f = img.astype(np.float64)
    if f.ndim == 2:
        f = f[..., None]

    if interpolation == "nearest":
        xi, yi = np.rint(xs).astype(int), np.rint(ys).astype(int)
        valid = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        out = f[np.clip(yi, 0, H - 1), np.clip(xi, 0, W - 1)]
        out[~valid] = border_value
    elif interpolation == "bilinear":
        # f(x,y) ~ (1-a)(1-b) f00 + a(1-b) f01 + (1-a)b f10 + ab f11
        x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
        a, b = (xs - x0)[..., None], (ys - y0)[..., None]

        def tap(yy, xx):
            v = f[np.clip(yy, 0, H - 1), np.clip(xx, 0, W - 1)]
            inside = ((xx >= 0) & (xx < W) & (yy >= 0) & (yy < H))[..., None]
            return np.where(inside, v, border_value)

        out = ((1 - a) * (1 - b) * tap(y0, x0) + a * (1 - b) * tap(y0, x0 + 1)
               + (1 - a) * b * tap(y0 + 1, x0) + a * b * tap(y0 + 1, x0 + 1))
    else:
        raise ValueError(f"unknown interpolation {interpolation!r}")

    out = to_uint8(out)
    return out[..., 0] if img.ndim == 2 else out


# --------------------------------------------------------------------------
# Warping
# --------------------------------------------------------------------------

def warp(img: np.ndarray, M: np.ndarray, out_size: tuple[int, int],
         interpolation: str = "bilinear", border_value: float = 0) -> np.ndarray:
    """Warp with a 2x3 affine or 3x3 projective matrix M (input -> output).

    out_size = (width, height). Inverse mapping: source = M^{-1} [u, v, 1]^T.
    """
    w, h = out_size
    Minv = np.linalg.inv(to_3x3(M))
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    den = Minv[2, 0] * u + Minv[2, 1] * v + Minv[2, 2]
    xs = (Minv[0, 0] * u + Minv[0, 1] * v + Minv[0, 2]) / den
    ys = (Minv[1, 0] * u + Minv[1, 1] * v + Minv[1, 2]) / den
    return _sample(img, xs, ys, interpolation, border_value)


def resize(img: np.ndarray, width: int, height: int, interpolation: str = "bilinear") -> np.ndarray:
    """Scaling with pixel-centre alignment:  x_src = (u + 0.5) * W/w - 0.5.

    (Aligning pixel centres instead of corners avoids a half-pixel shift and is
    the convention used by cv2.resize.)
    """
    H, W = img.shape[:2]
    # Sample positions are clamped to the image so the borders replicate
    # instead of fading to black (again matching cv2.resize).
    xs = np.clip((np.arange(width) + 0.5) * W / width - 0.5, 0, W - 1)
    ys = np.clip((np.arange(height) + 0.5) * H / height - 0.5, 0, H - 1)
    X, Y = np.meshgrid(xs, ys)
    return _sample(img, X, Y, interpolation, border_value=0)


def rotate_bound(img: np.ndarray, angle_deg: float, interpolation: str = "bilinear",
                 border_value: float = 0) -> tuple[np.ndarray, np.ndarray]:
    """Rotate about the centre and enlarge the canvas so nothing is cut off.

    Returns (rotated image, 2x3 matrix original -> rotated), the matrix is
    needed later to map detections back to the original image.
    """
    M, size = bound_rotation(img.shape[:2], angle_deg)
    return warp(img, M, size, interpolation, border_value), M


def bound_rotation(shape: tuple[int, int], angle_deg: float) -> tuple[np.ndarray, tuple[int, int]]:
    """Matrix and output (width, height) for a rotation that keeps the whole image."""
    H, W = shape
    M = rotation_matrix(angle_deg, ((W - 1) / 2, (H - 1) / 2))
    corners = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], float)
    c = apply_to_points(M, corners)
    new_w = int(np.ceil(c[:, 0].max() - c[:, 0].min())) + 1
    new_h = int(np.ceil(c[:, 1].max() - c[:, 1].min())) + 1
    M[0, 2] -= c[:, 0].min()
    M[1, 2] -= c[:, 1].min()
    return M, (new_w, new_h)
