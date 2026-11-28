"""Stage 7 - highlight the best-matching spine on the original photo."""

from __future__ import annotations

import cv2
import numpy as np


def draw_result(img_bgr: np.ndarray, spines: list, best_index: int | None,
                label: str = "") -> np.ndarray:
    out = img_bgr.copy() if img_bgr.ndim == 3 else cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    thick = max(2, out.shape[0] // 300)
    if best_index is not None:
        # darken everything except the found spine (arithmetic image operation:
        # g = alpha f outside the mask, W4)
        mask = np.zeros(out.shape[:2], np.uint8)
        cv2.fillPoly(mask, [spines[best_index].quad.round().astype(np.int32)], 255)
        dim = (out * 0.35).astype(np.uint8)
        out = np.where(mask[..., None] > 0, out, dim)
    for sp in spines:
        cv2.polylines(out, [sp.quad.round().astype(np.int32)], True, (200, 200, 200), max(1, thick // 2))
    if best_index is not None:
        q = spines[best_index].quad.round().astype(np.int32)
        cv2.polylines(out, [q], True, (0, 255, 0), thick * 2)
        if label:
            x, y = q[:, 0].min(), max(25, q[:, 1].min() - 10)
            cv2.putText(out, label, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                        out.shape[0] / 1200, (0, 255, 0), thick)
    return out


def draw_segmentation(img_bgr: np.ndarray, spines: list) -> np.ndarray:
    out = img_bgr.copy() if img_bgr.ndim == 3 else cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    thick = max(2, out.shape[0] // 400)
    rng = np.random.default_rng(1)
    for sp in spines:
        color = tuple(int(c) for c in rng.integers(60, 255, 3))
        q = sp.quad.round().astype(np.int32)
        cv2.polylines(out, [q], True, color, thick)
        c = q.mean(axis=0).astype(int)
        cv2.putText(out, str(sp.index), (int(c[0]) - 10, int(c[1])), cv2.FONT_HERSHEY_SIMPLEX,
                    out.shape[0] / 1500, color, thick)
    return out
