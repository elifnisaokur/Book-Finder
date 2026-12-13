"""Stage 5b - horizontal text: face-out covers and labels (OCR of the upright photo).

The spine pipeline assumes that the title runs ALONG a narrow vertical spine,
so every strip is rotated by +-90 degrees before OCR. A book standing face-out
shows its cover instead: the title is horizontal and the spine reading cannot
see it. So, in addition, the whole deskewed photo is read as it is:

  1. ONE geometric transform original -> upright image: scaling (longer side
     `upright_max_px`) followed by the rotation that removes the shelf tilt,
     applied in a single warp (inverse mapping + bilinear interpolation). When
     shrinking, a Gaussian low-pass filter is applied first (anti-aliasing, as in
     preprocessing).
  2. Tesseract in "sparse text" mode (--psm 11) on two versions of the image:
     the plain gray image and the contrast-enhanced one (median + CLAHE).
     Tesseract's internal global binarisation fails on different covers in the
     two versions (dark covers vs. glare), so their words are merged: a box
     covering more than half of already kept boxes is a duplicate, and the
     reading with the higher score conf/100 x (number of alphanumerics) wins, as
     in the orientation choice for spines.
  3. Grouping into text regions: psm 11 returns every line separately, but a
     cover has several lines (title, subtitle, author). Two words are linked if
     their boxes are closer than group_gap x their mean height, they stand in
     the same shelf row, and no spine/cover boundary of stage 2 (a long vertical
     line) lies between them. A text region is a connected component of this
     relation (union-find); the last two conditions keep it on the book it is
     printed on, even when stray OCR words would otherwise chain neighbouring
     covers together.
     Inside a region, lines are the connected components of "horizontal
     neighbours that overlap vertically" (this tolerates a cover leaning a few
     degrees); lines are read from top to bottom, words from left to right.
  4. The bounding box of a region is mapped back to the original photo with the
     inverse transform. When the region matches the query, this box is what gets
     highlighted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytesseract

from ..config import Config
from ..ip import geometry, intensity


@dataclass
class TextRegion:
    index: int
    text: str                       # words in reading order
    quad: np.ndarray                # 4x2 corners (TL, TR, BR, BL) in ORIGINAL image coords
    box: tuple                      # (x0, y0, x1, y1) in the upright image
    mean_conf: float
    row: int = -1                   # shelf row of stage 2, -1 = outside every row
    words: list = field(default_factory=list)   # [(text, conf, (x, y, w, h))], upright image


@dataclass
class UprightText:
    regions: list                   # list[TextRegion]
    image: np.ndarray               # upright gray image given to Tesseract
    words: list                     # all kept words (after merging the two versions)
    matrix: np.ndarray              # 3x3, original -> upright image coordinates


def read_upright_text(gray_full: np.ndarray, det, cfg: Config, ops) -> UprightText:
    """det: spine_detection.Detection (tilt, shelf rows and spine boundaries are used)."""
    upright, T = upright_image(gray_full, det.tilt_deg, cfg, ops)
    versions = [upright]
    if cfg.enhancement != "none":
        versions.append(_contrast(upright, cfg, ops))
    words = merge_words([ocr_words(v, cfg) for v in versions])

    # position of every word in the deskewed work image of stage 2
    to_work = det.deskew_matrix @ np.linalg.inv(T)
    rows, xs = _rows_and_columns(words, to_work, det)
    bounds = [np.asarray(p["merged_bounds"], float) for p in det.plots.get("profile", [])]

    def separated(i: int, j: int) -> bool:
        if rows[i] != rows[j]:
            return True
        if rows[i] < 0 or rows[i] >= len(bounds):
            return False
        (a0, a1), (b0, b1) = xs[i], xs[j]
        # a boundary in the horizontal gap between the two words (empty if they overlap in x,
        # e.g. a title above its subtitle)
        bx = bounds[rows[i]]
        return bool(np.any((bx > min(a1, b1)) & (bx < max(a0, b0))))

    T_inv = np.linalg.inv(T)
    H, W = upright.shape
    regions = []
    for group in group_words([w[2] for w in words], cfg.group_gap, separated):
        ws = reading_order([words[i] for i in group])
        text = " ".join(t for t, _, _ in ws)
        if sum(c.isalnum() for c in text) < 3:
            continue
        x0 = min(b[0] for _, _, b in ws)
        y0 = min(b[1] for _, _, b in ws)
        x1 = max(b[0] + b[2] for _, _, b in ws)
        y1 = max(b[1] + b[3] for _, _, b in ws)
        m = 0.3 * float(np.median([b[3] for _, _, b in ws]))   # small margin around the text
        x0, y0, x1, y1 = max(0, x0 - m), max(0, y0 - m), min(W - 1, x1 + m), min(H - 1, y1 + m)
        corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
        regions.append(TextRegion(index=0, text=text, quad=geometry.apply_to_points(T_inv, corners),
                                  box=(x0, y0, x1, y1), row=rows[group[0]], words=ws,
                                  mean_conf=float(np.mean([c for _, c, _ in ws]))))
    regions.sort(key=lambda r: (r.box[1], r.box[0]))           # top to bottom, then left to right
    for i, r in enumerate(regions):
        r.index = i
    return UprightText(regions=regions, image=upright, words=words, matrix=T)


def _rows_and_columns(words: list, to_work: np.ndarray, det) -> tuple[list, list]:
    """Shelf row of every word (by its centre, -1 if in no row) and its x extent
    (left, right) in the deskewed work image of stage 2."""
    rows, xs = [], []
    for _, _, (x, y, w, h) in words:
        pts = geometry.apply_to_points(to_work, np.array([[x, y], [x + w, y], [x + w, y + h],
                                                          [x, y + h], [x + w / 2, y + h / 2]], float))
        cy = pts[4, 1]
        rows.append(next((r for r, (a, b) in enumerate(det.rows) if a <= cy <= b), -1))
        xs.append((pts[:4, 0].min(), pts[:4, 0].max()))
    return rows, xs


# ---------------------------------------------------------------- step 1
def upright_image(gray_full: np.ndarray, tilt_deg: float, cfg: Config, ops) -> tuple[np.ndarray, np.ndarray]:
    """Scale + deskew in one warp. Returns the image and the 3x3 transform T (original -> upright)."""
    H, W = gray_full.shape
    s = min(cfg.upright_max_upscale, cfg.upright_max_px / max(H, W))
    src = gray_full
    if s < 1.0:                                       # anti-aliasing before shrinking
        sigma = 0.5 / s
        src = ops.gaussian_blur(gray_full, int(2 * np.ceil(3 * sigma) + 1), sigma)
    M_rot, size = geometry.bound_rotation((max(1, round(H * s)), max(1, round(W * s))), tilt_deg)
    T = geometry.to_3x3(M_rot) @ geometry.to_3x3(geometry.scale_matrix(s, s))
    # white border: Tesseract should not see the canvas corners as dark objects
    return ops.warp(src, T[:2], size, border_value=255), T


def _contrast(img: np.ndarray, cfg: Config, ops) -> np.ndarray:
    f = ops.median(img, 3)
    if cfg.enhancement == "clahe":
        return ops.clahe(f, cfg.upright_clahe_tiles, cfg.clahe_clip)
    if cfg.enhancement == "equalize":
        return ops.equalize(f)
    return intensity.contrast_stretch(f)


# ---------------------------------------------------------------- step 2
def ocr_words(img: np.ndarray, cfg: Config) -> list:
    """Words with their boxes: [(text, conf, (x, y, w, h))]."""
    d = pytesseract.image_to_data(img, lang=cfg.ocr_lang, config=f"--psm {cfg.upright_psm}",
                                  output_type=pytesseract.Output.DICT)
    words = []
    for i, txt in enumerate(d["text"]):
        txt, conf = txt.strip(), float(d["conf"][i])
        if txt and conf >= cfg.upright_min_conf and sum(c.isalnum() for c in txt) >= 2:
            words.append((txt, conf, (d["left"][i], d["top"][i], d["width"][i], d["height"][i])))
    return words


def _overlap(a: tuple, b: tuple) -> float:
    """Intersection area / area of the smaller box; boxes are (x, y, w, h)."""
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return ix * iy / max(1, min(a[2] * a[3], b[2] * b[3]))


def _word_score(w: tuple) -> float:
    """Same measure as for the spine orientations (ocr.py): conf/100 x number of alphanumerics.
    A complete reading ("ISTAN") beats a confident fragment of it ("IST")."""
    return w[1] / 100.0 * sum(c.isalnum() for c in w[0])


def merge_words(word_lists: list) -> list:
    """Union of several OCR results. A new word that overlaps kept words replaces them
    only if its score is higher than theirs together ("BETTANY" vs. "BETT" + "ANY")."""
    kept: list = []
    for words in word_lists:
        for w in words:
            dup = [k for k, v in enumerate(kept) if _overlap(w[2], v[2]) > 0.5]
            if not dup:
                kept.append(w)
            elif _word_score(w) > sum(_word_score(kept[k]) for k in dup):
                kept = [v for k, v in enumerate(kept) if k not in dup] + [w]
    return kept


# ---------------------------------------------------------------- step 3
def _components(n: int, linked) -> list[list[int]]:
    """Connected components of the relation linked(i, j) (union-find)."""
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if root(i) != root(j) and linked(i, j):
                parent[root(i)] = root(j)
    groups: dict = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    return list(groups.values())


def _gaps(a: tuple, b: tuple) -> tuple[float, float]:
    """Horizontal and vertical gap between two (x, y, w, h) boxes (0 if they overlap)."""
    dx = max(0, max(a[0], b[0]) - min(a[0] + a[2], b[0] + b[2]))
    dy = max(0, max(a[1], b[1]) - min(a[1] + a[3], b[1] + b[3]))
    return dx, dy


def group_words(boxes: list, gap: float, separated=None) -> list[list[int]]:
    """Words closer than gap x (mean height of the two) in both directions, and not
    separated, are linked."""
    def linked(i, j):
        dx, dy = _gaps(boxes[i], boxes[j])
        d = gap * 0.5 * (boxes[i][3] + boxes[j][3])
        return dx <= d and dy <= d and not (separated and separated(i, j))
    return _components(len(boxes), linked)


def reading_order(words: list) -> list:
    """Lines from top to bottom, words in a line from left to right.

    Two words are on the same line if they overlap vertically by at least 30 % of
    the smaller height and the horizontal gap between them is at most 1.5 heights;
    lines are the connected components of this relation. Chaining neighbours (and
    not comparing every word with the first one of the line) tolerates covers that
    lean a few degrees.
    """
    boxes = [w[2] for w in words]

    def same_line(i, j):
        a, b = boxes[i], boxes[j]
        dx, _ = _gaps(a, b)
        v = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
        return v >= 0.3 * min(a[3], b[3]) and dx <= 1.5 * max(a[3], b[3])

    lines = _components(len(words), same_line)
    lines.sort(key=lambda ln: np.mean([boxes[i][1] + boxes[i][3] / 2 for i in ln]))
    return [words[i] for ln in lines for i in sorted(ln, key=lambda i: boxes[i][0])]
