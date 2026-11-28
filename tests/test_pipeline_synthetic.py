"""End-to-end smoke test on a synthetic shelf (needs the tesseract binary)."""

import shutil

import pytest

from bookfinder.config import Config
from bookfinder.evaluation import match_detections
from bookfinder.finder import BookFinder
from bookfinder.synthetic import Degradation, make_sample

pytestmark = pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")


@pytest.mark.parametrize("backend", ["scratch", "opencv"])
def test_find_book_on_clean_synthetic_shelf(backend):
    img, ann = make_sample(seed=7, d=Degradation(tilt_deg=4))
    finder = BookFinder(Config(backend=backend))
    an = finder.analyze(img)

    m = match_detections([r.spine.quad for r in an.spines], [b["polygon"] for b in ann["books"]], img.shape)
    assert len(m) >= 0.8 * len(ann["books"])           # spine recall >= 80 %

    gi = next(i for i in m)                             # a correctly detected book
    target = ann["books"][gi]["title"]
    ranking = finder.query(an, target)
    assert ranking[0]["spine"] == m[gi]
    assert ranking[0]["score"] >= finder.cfg.match_threshold
