"""Evaluation metrics (defined in docs/ALGORITHMS.md, section 'Evaluation metrics').

Detection    a detected spine is a true positive if its IoU with an unmatched
             ground-truth spine polygon is >= 0.5 (greedy one-to-one matching).
             precision = TP / #detected, recall = TP / #ground truth
Recognition  title CER = edit distance between the normalised GT title and the
             best-matching window of the OCR text, divided by the title length
             (measured on correctly detected spines only).
Retrieval    for every GT book, query its title; success@k if one of the top-k
             ranked spines overlaps the GT spine (IoU >= 0.5).
Time         per-stage wall-clock time per image.
"""

from __future__ import annotations

import cv2
import numpy as np

from .pipeline import matching


def polygon_iou(p: np.ndarray, q: np.ndarray, shape: tuple) -> float:
    """IoU of two polygons, computed by rasterising them into binary masks
    (logical AND / OR of binary images, W4)."""
    a = np.zeros(shape[:2], np.uint8)
    b = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(a, [np.round(p).astype(np.int32)], 1)
    cv2.fillPoly(b, [np.round(q).astype(np.int32)], 1)
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def match_detections(det_quads: list, gt_polys: list, shape: tuple, thr: float = 0.5) -> dict:
    """Greedy one-to-one matching by descending IoU. Returns {gt_index: det_index}."""
    pairs = []
    for i, g in enumerate(gt_polys):
        for j, d in enumerate(det_quads):
            iou = polygon_iou(np.asarray(g), np.asarray(d), shape)
            if iou >= thr:
                pairs.append((iou, i, j))
    pairs.sort(reverse=True)
    used_g, used_d, out = set(), set(), {}
    for iou, i, j in pairs:
        if i not in used_g and j not in used_d:
            out[i] = j
            used_g.add(i); used_d.add(j)
    return out


def title_cer(title: str, ocr_text: str) -> float:
    t = matching.normalize(title).replace(" ", "")
    o = matching.normalize(ocr_text).replace(" ", "")
    if not t:
        return 0.0
    if len(o) <= len(t):
        return matching.levenshtein(t, o) / len(t)
    n = len(t)
    return min(matching.levenshtein(t, o[i:i + n]) for i in range(len(o) - n + 1)) / len(t)
