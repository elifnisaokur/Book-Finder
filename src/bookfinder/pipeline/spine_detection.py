"""Stage 2 - book spine detection and segmentation (version 1: gradient based).

Idea: neighbouring spines are separated by long, (almost) parallel, (almost)
vertical intensity edges. Text on a spine also produces edges, but these are
short and scattered. So we

  A. estimate the dominant edge orientation of the shelf from a
     magnitude-weighted histogram of Sobel gradient directions, and rotate the
     image so the spines become exactly vertical (global deskew);
  B. keep pixels whose gradient is strong AND mostly horizontal (= vertical edge);
  C. measure, with a long vertical box filter, how densely such pixels are
     stacked on top of each other; thresholding that density keeps only long
     vertical lines (a linear filter followed by a nonlinear decision);
  R. project onto the y axis to find the shelf ROWS: a photo often shows several
     shelves, and a shelf board (horizontal wood grain and edges) contains no
     long vertical lines, so the row profile drops to ~0 between two rows of
     books. Steps D-H are then run separately for every row, so that no spine
     can cross a shelf board;
  D. project onto the x axis: profile(x) = fraction of column x covered by long
     vertical lines; peaks of the profile are spine boundaries;
  E. consecutive boundaries define the spine regions, which are mapped back to
     the original image with the inverse of the geometric transforms.

Relation to the literature: Tsai et al. (2011) and Talker & Moses (2014) also
segment spines from long line segments (Canny + Hough). Version 2 of this
module will replace steps B-D by Canny + Hough lines once those lectures are
covered, and the two versions will be compared in the report.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import Config
from ..ip import filters, geometry


@dataclass
class Spine:
    index: int
    x0: int                       # left / right boundary in the deskewed work image
    x1: int
    y0: int
    y1: int
    quad: np.ndarray              # 4x2 corners (TL, TR, BR, BL) in ORIGINAL image coords
    wide: bool = False            # wider than max_spine_frac -> possibly several books
    row: int = 0                  # shelf row (0 = top) the spine stands in


@dataclass
class Detection:
    tilt_deg: float
    spines: list
    deskew_matrix: np.ndarray     # original -> deskewed work coordinates (3x3)
    rows: list = field(default_factory=list)       # (y0, y1) of each shelf row, deskewed work coords
    row_quads: list = field(default_factory=list)  # the same rows as 4x2 quads in ORIGINAL coords
    stages: dict = field(default_factory=dict)
    plots: dict = field(default_factory=dict)


# ---------------------------------------------------------------- step A
def estimate_tilt(work: np.ndarray, cfg: Config, ops) -> tuple[float, dict]:
    gx, gy = ops.sobel(work)
    mag = filters.gradient_magnitude(gx, gy)
    phi = filters.gradient_orientation_deg(gx, gy)
    # gradient directions alpha and alpha+180 describe the same edge -> fold to [-90, 90)
    phi = (phi + 90.0) % 180.0 - 90.0
    strong = mag > np.percentile(mag, cfg.edge_percentile)
    sel = strong & (np.abs(phi) <= cfg.max_tilt_deg)
    edges = np.arange(-cfg.max_tilt_deg, cfg.max_tilt_deg + cfg.tilt_bin_deg, cfg.tilt_bin_deg)
    hist, _ = np.histogram(phi[sel], bins=edges, weights=mag[sel])
    hist_s = filters.gaussian_smooth_1d(hist.astype(float), 2.0)
    centers = (edges[:-1] + edges[1:]) / 2
    angle = float(centers[int(np.argmax(hist_s))]) if hist_s.max() > 0 else 0.0
    return angle, {"centers": centers, "hist": hist, "hist_smooth": hist_s, "angle": angle}


# ---------------------------------------------------------------- step D helper
def find_peaks(profile: np.ndarray, min_dist: int, rel_height: float) -> list[int]:
    """Local maxima above rel_height * max, with greedy non-maximum suppression."""
    p = profile
    if p.max() <= 0:
        return []
    cand = [i for i in range(1, len(p) - 1)
            if p[i] >= p[i - 1] and p[i] > p[i + 1] and p[i] >= rel_height * p.max()]
    cand.sort(key=lambda i: p[i], reverse=True)
    kept: list[int] = []
    for i in cand:
        if all(abs(i - j) >= min_dist for j in kept):
            kept.append(i)
    return sorted(kept)


def _odd(n: int) -> int:
    n = max(3, int(n))
    return n if n % 2 == 1 else n + 1


# ---------------------------------------------------------------- main
def detect_spines(work: np.ndarray, work_color: np.ndarray, scale: float, cfg: Config, ops) -> Detection:
    stages, plots = {}, {}

    # A. global deskew ------------------------------------------------------
    tilt, tilt_info = estimate_tilt(work, cfg, ops)
    plots["tilt"] = tilt_info
    M_rot, size = geometry.bound_rotation(work.shape, tilt)
    deskewed = ops.warp(work, M_rot, size, border_value=0)
    valid = ops.warp(np.full_like(work, 255), M_rot, size, border_value=0) == 255
    # shrink the valid region a little so the artificial canvas border is ignored
    valid = ops.box_filter(valid.astype(np.uint8), 7, 7) > 0.999
    stages["04_deskewed"] = deskewed

    deskew_color = ops.warp(work_color, M_rot, size, border_value=0)

    # B. strong, vertical edges --------------------------------------------
    # Gradient of the COLOR image: two spines with different colors can have the
    # same gray level (e.g. red and green, both Y ~ 90), so the gray gradient
    # would miss the boundary between them.
    gx, gy = color_sobel(deskew_color, cfg, ops)
    mag = filters.gradient_magnitude(gx, gy)
    stages["05_gradient_mag"] = mag
    T = np.percentile(mag[valid], cfg.edge_percentile) if valid.any() else mag.max()
    vert = (np.abs(gx) > T) & (np.abs(gx) > cfg.verticality_ratio * np.abs(gy)) & valid
    stages["06_vertical_edges"] = vert

    # C. long vertical lines --------------------------------------------------
    h, w = deskewed.shape
    Lh = _odd(cfg.line_len_frac * h)
    density = ops.box_filter(vert.astype(np.float64), Lh, 1)
    longline = (density >= cfg.line_density) & valid
    stages["07_long_lines"] = longline

    # R. shelf rows (row projection of the long lines) -------------------------
    rows, plots["rows"] = find_shelf_rows(longline, valid, cfg, pad=Lh // 2)

    edges = mag > T
    horiz = (np.abs(gy) > T) & (np.abs(gy) > cfg.verticality_ratio * np.abs(gx)) & valid
    T_full = geometry.to_3x3(M_rot) @ geometry.to_3x3(geometry.scale_matrix(scale, scale))
    T_inv = np.linalg.inv(T_full)
    min_w = max(3, int(cfg.min_spine_frac * w))
    spines, profiles = [], []
    for r, (ra, rb) in enumerate(rows):
        rs = slice(ra, rb + 1)
        # D-F. column profile of this row -> spine boundaries ---------------------
        bounds, prof = column_boundaries(longline[rs], valid[rs], deskew_color[rs], cfg, min_w)
        prof.update(y0=ra, y1=rb)
        profiles.append(prof)

        # G. vertical extent + H. reject segments without any text/edges -------
        for xa, xb in zip(bounds[:-1], bounds[1:]):
            if xb - xa < min_w:
                continue
            ya, yb = vertical_extent(horiz[rs, xa:xb], valid[rs, xa:xb], cfg)
            ya, yb = ya + ra, yb + ra
            if yb - ya < 2 * min_w:
                continue
            m = 2 if xb - xa > 8 else 0      # ignore the boundary edges themselves
            if edges[ya:yb, xa + m:xb - m].mean() < cfg.min_edge_density:
                continue
            corners = np.array([[xa, ya], [xb, ya], [xb, yb], [xa, yb]], float)
            quad = geometry.apply_to_points(T_inv, corners)
            spines.append(Spine(index=len(spines), x0=xa, x1=xb, y0=ya, y1=yb, quad=quad,
                                wide=(xb - xa) > cfg.max_spine_frac * w, row=r))
    plots["profile"] = profiles

    row_quads = [geometry.apply_to_points(T_inv, np.array([[0, a], [w - 1, a], [w - 1, b], [0, b]], float))
                 for a, b in rows]
    return Detection(tilt_deg=tilt, spines=spines, deskew_matrix=T_full, rows=rows,
                     row_quads=row_quads, stages=stages, plots=plots)


# ---------------------------------------------------------------- step R
def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Maximal runs of True in a 1-D mask as (first, last) index pairs."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def find_shelf_rows(longline: np.ndarray, valid: np.ndarray, cfg: Config, pad: int = 0):
    """Shelf rows from the row projection of the long vertical lines.

    rprof(y) = fraction of the valid width of image row y covered by long
    vertical lines. Inside a row of books every spine boundary contributes; a
    shelf board (its wood grain and front edge are horizontal) or the empty wall
    above the books contributes almost nothing. The smoothed profile is
    thresholded with HYSTERESIS (as in Canny): a row is a run where the profile
    is >= row_thr_lo * max that contains at least one point >= row_thr * max.
    The high threshold makes sure the run really holds books, the low one lets it
    reach the tops of the tallest books, where only a few boundaries remain.
    Neighbouring rows are separated at the minimum of the profile between them
    (the board); each row is padded by `pad` px (the box filter of step C
    shortens a line at its ends) without crossing that cut.
    If nothing qualifies, the whole image is one row (the behaviour of v1).
    """
    h = longline.shape[0]
    raw = longline.sum(axis=1) / np.maximum(valid.sum(axis=1), 1)
    smooth = filters.gaussian_smooth_1d(raw, cfg.row_sigma_frac * h)
    peak = smooth.max()
    hi, lo = cfg.row_thr * peak, cfg.row_thr_lo * peak
    runs = [(a, b) for a, b in _runs(smooth >= lo) if peak > 0
            and smooth[a:b + 1].max() >= hi and b - a + 1 >= cfg.min_row_frac * h]
    if runs:
        cuts = [a_end + int(np.argmin(smooth[a_end:b_start + 1]))
                for (_, a_end), (b_start, _) in zip(runs[:-1], runs[1:])]
        tops, bottoms = [0] + cuts, cuts + [h - 1]
        rows = [(int(max(tops[i], a - pad)), int(min(bottoms[i], b + pad))) for i, (a, b) in enumerate(runs)]
    else:
        rows = [(0, h - 1)]
    return rows, {"raw": raw, "smooth": smooth, "thr": hi, "thr_lo": lo, "rows": rows}


# ---------------------------------------------------------------- steps D-F
def column_boundaries(longline: np.ndarray, valid: np.ndarray, color: np.ndarray, cfg: Config,
                      min_w: int) -> tuple[list, dict]:
    """Spine boundaries (x positions) inside one shelf row.

    D. profile(x) = fraction of column x of the row covered by long lines,
       smoothed; its peaks are the boundary candidates;
    E. the outermost valid columns close the first and the last segment;
    F. weak boundaries between parts of the same dominant color are removed.
    """
    h, w = longline.shape
    col_valid = valid.sum(axis=0)
    profile = longline.sum(axis=0) / np.maximum(col_valid, 1)
    profile_s = filters.gaussian_smooth_1d(profile, cfg.profile_sigma)
    peaks = find_peaks(profile_s, min_w, cfg.peak_rel_height)

    cols = np.where(col_valid > 0.5 * h)[0]
    if cols.size == 0:
        cols = np.arange(w)
    left, right = int(cols[0]), int(cols[-1])
    inner = [p for p in peaks if left + min_w <= p <= right - min_w]
    bounds = [left] + inner + [right]
    strength = [np.inf] + [profile_s[p] / max(profile_s.max(), 1e-9) for p in inner] + [np.inf]
    bounds = merge_by_dominant_color(color, valid, bounds, strength, cfg)
    return bounds, {"raw": profile, "smooth": profile_s, "peaks": peaks, "merged_bounds": bounds}


# ---------------------------------------------------------------- step B helper
def color_sobel(color: np.ndarray, cfg: Config, ops) -> tuple[np.ndarray, np.ndarray]:
    """Sobel gradient of a 3-channel image.

    Each channel (B, G, R) is smoothed and differentiated separately; at every
    pixel we keep (gx, gy) of the channel with the largest gradient magnitude.
    An edge therefore exists wherever ANY channel changes, not only where the
    luminance changes.
    """
    best_gx = best_gy = best_mag = None
    for c in range(color.shape[2]):
        ch = np.ascontiguousarray(color[..., c])
        if cfg.denoise == "gaussian":
            ch = ops.gaussian_blur(ch, cfg.gaussian_ksize, cfg.gaussian_sigma)
        elif cfg.denoise == "median":
            ch = ops.median(ch, cfg.median_ksize)
        gx, gy = ops.sobel(ch)
        mag = filters.gradient_magnitude(gx, gy)
        if best_mag is None:
            best_gx, best_gy, best_mag = gx, gy, mag
        else:
            take = mag > best_mag
            best_gx = np.where(take, gx, best_gx)
            best_gy = np.where(take, gy, best_gy)
            best_mag = np.maximum(mag, best_mag)
    return best_gx, best_gy


# ---------------------------------------------------------------- step F
def dominant_color(region: np.ndarray, bins: int) -> np.ndarray:
    """Per-channel histogram mode (quantised to `bins` levels).

    The mode, not the mean, is used on purpose: the title text covers a
    minority of the spine, so the most frequent color is the spine background,
    whereas the mean would be pulled towards the text color.
    """
    q = (region.reshape(-1, region.shape[-1]).astype(int) * bins) // 256
    return np.array([np.bincount(q[:, c], minlength=bins).argmax() for c in range(q.shape[1])])


def merge_by_dominant_color(color: np.ndarray, valid: np.ndarray, bounds: list, strength: list,
                            cfg: Config) -> list:
    """Remove weak boundaries that separate two parts with the same dominant color."""
    bounds, strength = list(bounds), list(strength)
    changed = True
    while changed and len(bounds) > 2:
        changed = False
        doms = []
        for xa, xb in zip(bounds[:-1], bounds[1:]):
            region = color[:, xa:xb][valid[:, xa:xb]]
            doms.append(dominant_color(region[:, None, :], cfg.color_bins) if region.size else None)
        # try the weakest boundary first
        for i in sorted(range(1, len(bounds) - 1), key=lambda k: strength[k]):
            a, b = doms[i - 1], doms[i]
            if a is None or b is None or strength[i] >= cfg.merge_max_strength:
                continue
            if np.abs(a - b).max() <= cfg.merge_color_tol:
                del bounds[i], strength[i]
                changed = True
                break
    return bounds


# ---------------------------------------------------------------- step G
def vertical_extent(horiz: np.ndarray, valid: np.ndarray, cfg: Config) -> tuple[int, int]:
    """Top and bottom of a spine from the row projection of horizontal-edge pixels.

    top    = first row (from above) in the upper half whose horizontal edge covers
             at least extent_min_frac of the segment width
    bottom = last such row in the lower half
    The outermost qualifying row is used, not the strongest one: horizontal
    strokes of large letters can be strong too, but they lie inside the spine.
    If no row qualifies (book cut by the image border) the valid extent is used.
    """
    rows = np.where(valid.mean(axis=1) > 0.5)[0]
    if rows.size == 0:
        return 0, 0
    y_lo, y_hi = int(rows[0]), int(rows[-1])
    prof = horiz.mean(axis=1)
    mid = (y_lo + y_hi) // 2
    upper = np.where(prof[y_lo:mid] >= cfg.extent_min_frac)[0]
    lower = np.where(prof[mid:y_hi + 1] >= cfg.extent_min_frac)[0]
    top = y_lo + int(upper[0]) if upper.size else y_lo
    bot = mid + int(lower[-1]) if lower.size else y_hi
    return top, bot
