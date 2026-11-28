"""Two interchangeable implementations of the same operations.

The pipeline only talks to an `Ops` object, so the whole system can run on our
own NumPy code ("scratch") or on OpenCV ("opencv"). This gives us:
  * a correctness check (tests compare the two outputs), and
  * an experiment for the report: runtime of scratch vs. optimised C++ code.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import color, filters, geometry, histogram


class ScratchOps:
    name = "scratch"

    def gray(self, img):                       return color.bgr_to_gray(img)
    def gaussian_blur(self, img, ksize, sigma): return filters.gaussian_blur(img, ksize, sigma)
    def median(self, img, ksize):              return filters.median_filter(img, ksize)
    def sobel(self, img):                      return filters.sobel(img)
    def box_filter(self, img, m, n):           return filters.box_filter(img, m, n)
    def equalize(self, img):                   return histogram.equalize(img)
    def clahe(self, img, tiles, clip):         return histogram.clahe(img, tiles, clip)
    def otsu(self, img):                       return histogram.otsu_threshold(img)
    def unsharp(self, img, sigma, amount):     return filters.unsharp_mask(img, sigma, amount)
    def resize(self, img, w, h):               return geometry.resize(img, w, h, "bilinear")

    def warp(self, img, M, size, border_value=0):
        return geometry.warp(img, M, size, "bilinear", border_value)


class OpenCVOps:
    name = "opencv"

    def gray(self, img):
        return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    def gaussian_blur(self, img, ksize, sigma):
        return cv2.GaussianBlur(img, (ksize, ksize), sigma)

    def median(self, img, ksize):
        return cv2.medianBlur(img, ksize)

    def sobel(self, img):
        return (cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3),
                cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3))

    def box_filter(self, img, m, n):
        return cv2.blur(img.astype(np.float64), (n, m))

    def equalize(self, img):
        return cv2.equalizeHist(img)

    def clahe(self, img, tiles, clip):
        return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles[1], tiles[0])).apply(img)

    def otsu(self, img):
        t, _ = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return int(t)

    def unsharp(self, img, sigma, amount):
        blurred = cv2.GaussianBlur(img.astype(np.float64), (0, 0), sigma)
        return color.to_uint8(img + amount * (img - blurred))

    def resize(self, img, w, h):
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)

    def warp(self, img, M, size, border_value=0):
        if M.shape == (2, 3):
            return cv2.warpAffine(img, M, size, flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=border_value)
        return cv2.warpPerspective(img, M, size, flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=border_value)


def get_ops(name: str):
    if name == "scratch":
        return ScratchOps()
    if name == "opencv":
        return OpenCVOps()
    raise ValueError(f"unknown backend {name!r}")
