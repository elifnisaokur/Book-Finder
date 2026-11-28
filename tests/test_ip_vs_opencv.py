"""Each from-scratch operation is checked against OpenCV (the reference).

Small differences (<= 1-2 gray levels) are expected where OpenCV uses
fixed-point arithmetic internally; the tolerances below document this.
"""

import cv2
import numpy as np
import pytest

from bookfinder.ip import color, filters, geometry, histogram, intensity

rng = np.random.default_rng(0)


@pytest.fixture
def gray():
    # smooth structure + noise, so the test is not trivially uniform
    y, x = np.mgrid[0:120, 0:160]
    img = 128 + 60 * np.sin(x / 9.0) * np.cos(y / 13.0) + rng.normal(0, 15, (120, 160))
    return color.to_uint8(img)


@pytest.fixture
def bgr(gray):
    return np.dstack([gray, np.roll(gray, 7, 1), 255 - gray])


def test_gray_conversion(bgr):
    diff = np.abs(color.bgr_to_gray(bgr).astype(int) - cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    assert diff.max() <= 1


def test_correlation_matches_filter2d(gray):
    k = rng.normal(size=(5, 3))
    ours = filters.correlate2d(gray, k)
    ref = cv2.filter2D(gray.astype(np.float64), cv2.CV_64F, k, borderType=cv2.BORDER_REFLECT_101)
    assert np.allclose(ours, ref)


def test_convolution_is_flipped_correlation(gray):
    k = rng.normal(size=(3, 3))
    assert np.allclose(filters.convolve2d(gray, k), filters.correlate2d(gray, k[::-1, ::-1]))


def test_gaussian_kernel():
    # NOTE: for sigma <= 0 and small ksize (<= 9) OpenCV does not sample a
    # Gaussian; it returns fixed binomial coefficients (e.g. [1 6 15 20 15 6 1]/64),
    # so only explicit sigmas are compared here.
    for ksize, sigma in [(5, 1.0), (7, 1.4), (9, 2.5), (15, 0)]:
        ref = cv2.getGaussianKernel(ksize, sigma).ravel()
        assert np.allclose(filters.gaussian_kernel1d(ksize, sigma), ref, atol=1e-6)


def test_gaussian_blur(gray):
    diff = np.abs(filters.gaussian_blur(gray, 5, 1.2).astype(int) - cv2.GaussianBlur(gray, (5, 5), 1.2))
    assert diff.max() <= 1


def test_median(gray):
    for k in (3, 5):
        assert np.array_equal(filters.median_filter(gray, k), cv2.medianBlur(gray, k))


def test_sobel(gray):
    gx, gy = filters.sobel(gray)
    assert np.allclose(gx, cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3))
    assert np.allclose(gy, cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3))


def test_laplacian(gray):
    ref = cv2.Laplacian(gray, cv2.CV_64F, ksize=1)   # ksize=1 -> the 4-neighbour kernel
    assert np.allclose(filters.laplacian(gray), ref)


def test_equalization_textbook_example():
    """Gonzalez & Woods Example 3.5 (also on the W5-6 / W7 slides):
    3-bit 64x64 image, n_k = 790, 1023, 850, 656, 329, 245, 122, 81
    -> s_k = 1, 3, 5, 6, 6, 7, 7, 7"""
    hist = np.array([790, 1023, 850, 656, 329, 245, 122, 81])
    lut = histogram.equalization_lut(hist)
    assert lut.tolist() == [1, 3, 5, 6, 6, 7, 7, 7]


def test_equalize_close_to_opencv(gray):
    # OpenCV subtracts cdf_min before scaling; the textbook formula does not,
    # so the two may differ slightly at the dark end.
    diff = np.abs(histogram.equalize(gray).astype(int) - cv2.equalizeHist(gray))
    assert diff.mean() < 2.0


def test_otsu(gray):
    t_ref, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    assert abs(histogram.otsu_threshold(gray) - t_ref) <= 1


def test_clahe_close_to_opencv(gray):
    ours = histogram.clahe(gray, (4, 4), 2.0)
    ref = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    assert np.abs(ours.astype(int) - ref).mean() < 6.0


def test_negative_and_gamma(gray):
    assert np.array_equal(intensity.negative(gray), 255 - gray)
    assert np.array_equal(intensity.gamma_transform(gray, 1.0), gray)


def test_rotation_matrix():
    ours = geometry.rotation_matrix(17.0, (40.5, 30.0), 1.3)
    assert np.allclose(ours, cv2.getRotationMatrix2D((40.5, 30.0), 17.0, 1.3))


def test_warp_affine(gray):
    M = cv2.getRotationMatrix2D((80, 60), 12.0, 1.0)
    ours = geometry.warp(gray, M, (160, 120))
    ref = cv2.warpAffine(gray, M, (160, 120), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    inner = (slice(15, -15), slice(15, -15))   # ignore the border region
    assert np.abs(ours[inner].astype(int) - ref[inner]).max() <= 2


def test_homography():
    src = np.array([[10, 12], [200, 30], [190, 300], [5, 280]], float)
    dst = np.array([[0, 0], [100, 0], [100, 300], [0, 300]], float)
    ref = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
    assert np.allclose(geometry.homography_from_points(src, dst), ref, atol=1e-6)


def test_resize(gray):
    for w, h in [(80, 60), (240, 200)]:
        ours = geometry.resize(gray, w, h)
        ref = cv2.resize(gray, (w, h), interpolation=cv2.INTER_LINEAR)
        assert np.abs(ours.astype(int) - ref).max() <= 2
