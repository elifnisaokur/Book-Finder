"""Stage 7 - highlight the matching books on the original photo."""

from __future__ import annotations

import cv2
import numpy as np

GREEN, YELLOW, GRAY = (0, 255, 0), (0, 215, 255), (200, 200, 200)   # BGR


def _label(img: np.ndarray, text: str, org: tuple, scale: float, color: tuple, thick: int) -> None:
    """Text with a dark outline so it stays readable on any background."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2 * max(1, thick // 2))
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def draw_result(img_bgr: np.ndarray, spines: list, highlights: list) -> np.ndarray:
    """highlights: [{"quad": 4x2, "label": str, "best": bool}], best match first.

    The best match is drawn in green, other candidates above the matching
    threshold in yellow (a short query such as "istanbul" can be part of several
    titles). Everything outside the highlighted regions is darkened
    (g = alpha f outside the mask, an arithmetic image operation, W4).
    """
    out = img_bgr.copy() if img_bgr.ndim == 3 else cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    thick = max(2, out.shape[0] // 300)
    if highlights:
        mask = np.zeros(out.shape[:2], np.uint8)
        for h in highlights:
            cv2.fillPoly(mask, [h["quad"].round().astype(np.int32)], 255)
        dim = (out * 0.35).astype(np.uint8)
        out = np.where(mask[..., None] > 0, out, dim)
    for sp in spines:
        cv2.polylines(out, [sp.quad.round().astype(np.int32)], True, GRAY, max(1, thick // 2))
    for h in reversed(highlights):                      # the best one is drawn last, on top
        q = h["quad"].round().astype(np.int32)
        color, t = (GREEN, thick * 2) if h["best"] else (YELLOW, thick)
        cv2.polylines(out, [q], True, color, t)
        if h["label"]:
            scale = out.shape[0] / (1200 if h["best"] else 1800)
            x, y = q[:, 0].min(), max(25, q[:, 1].min() - 10)
            _label(out, h["label"], (int(x), int(y)), scale, color, thick if h["best"] else max(1, thick // 2))
    return out


def draw_segmentation(img_bgr: np.ndarray, spines: list, row_quads: list | None = None) -> np.ndarray:
    out = img_bgr.copy() if img_bgr.ndim == 3 else cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    thick = max(2, out.shape[0] // 400)
    for q in row_quads or []:                           # shelf rows: thin white bands
        cv2.polylines(out, [np.asarray(q).round().astype(np.int32)], True, (255, 255, 255), max(1, thick // 2))
    rng = np.random.default_rng(1)
    for sp in spines:
        color = tuple(int(c) for c in rng.integers(60, 255, 3))
        q = sp.quad.round().astype(np.int32)
        cv2.polylines(out, [q], True, color, thick)
        c = q.mean(axis=0).astype(int)
        cv2.putText(out, str(sp.index), (int(c[0]) - 10, int(c[1])), cv2.FONT_HERSHEY_SIMPLEX,
                    out.shape[0] / 1500, color, thick)
    return out


def draw_text_regions(ut) -> np.ndarray:
    """Upright image with the OCR word boxes (thin, green) and the text regions (orange, Y<i>)."""
    out = cv2.cvtColor(ut.image, cv2.COLOR_GRAY2BGR)
    thick = max(1, out.shape[0] // 600)
    for _, _, (x, y, w, h) in ut.words:
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 180, 0), thick)
    for r in ut.regions:
        x0, y0, x1, y1 = (int(round(v)) for v in r.box)
        cv2.rectangle(out, (x0, y0), (x1, y1), (0, 140, 255), 2 * thick)
        _label(out, f"T{r.index}", (x0, max(15, y0 - 6)), out.shape[0] / 1800, (0, 140, 255), thick)
    return out
