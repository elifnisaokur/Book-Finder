"""Shelf rows (stage 2, step R) and horizontal text regions (stage 5b).

The unit tests need no Tesseract; the end-to-end cover test is skipped without it.
"""

import shutil

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from bookfinder.config import Config
from bookfinder.evaluation import match_detections
from bookfinder.finder import BookFinder
from bookfinder.ip.backends import get_ops
from bookfinder.pipeline import preprocess, spine_detection, upright_text
from bookfinder.synthetic import Degradation, _fonts, make_sample


# ---------------------------------------------------------------- shelf rows
def _two_band_lines(h=400, w=300, bands=((20, 170), (230, 380))):
    longline = np.zeros((h, w), bool)
    for a, b in bands:
        longline[a:b + 1, ::20] = True              # a spine boundary every 20 columns
        longline[a:b + 1, 1::20] = True
    return longline, np.ones((h, w), bool)


def test_rows_are_separated_at_the_board():
    longline, valid = _two_band_lines()
    rows, info = spine_detection.find_shelf_rows(longline, valid, Config(), pad=0)
    assert len(rows) == 2
    (a0, a1), (b0, b1) = rows
    assert a0 <= 25 and 165 <= a1 < b0 <= 235 and b1 >= 375     # each band inside its row
    assert 170 <= a1 <= 230                                      # the cut lies on the "board"


def test_no_lines_gives_one_row():
    rows, _ = spine_detection.find_shelf_rows(np.zeros((100, 50), bool), np.ones((100, 50), bool), Config())
    assert rows == [(0, 99)]


def test_spines_never_cross_a_shelf_board():
    """Two synthetic shelves stacked with a board between them: two rows, and every
    detected spine lies inside one shelf (detection only, no OCR).

    work_height is doubled so that each shelf is analysed at the same resolution as
    a single synthetic shelf; at 900 px each book would be half as wide (a real
    trade-off for photos with many shelves, see docs/ALGORITHMS.md)."""
    top, ann_top = make_sample(seed=3, d=Degradation())
    bottom, ann_bottom = make_sample(seed=4, d=Degradation())
    board = np.full((80, top.shape[1], 3), (150, 180, 200), np.uint8)       # light wood
    img = np.vstack([top, board, bottom])
    off = top.shape[0] + board.shape[0]

    cfg, ops = Config(backend="opencv", work_height=1800), get_ops("opencv")
    prep = preprocess.preprocess(img, cfg, ops)
    det = spine_detection.detect_spines(prep.work, prep.work_color, prep.scale, cfg, ops)
    assert len(det.rows) == 2

    tol = 0.03 * img.shape[0]
    for sp in det.spines:
        y0, y1 = sp.quad[:, 1].min(), sp.quad[:, 1].max()
        in_top = y1 <= top.shape[0] + tol
        in_bottom = y0 >= off - tol
        assert in_top or in_bottom, f"spine {sp.index} spans y {y0:.0f}-{y1:.0f}"

    gts = [b["polygon"] for b in ann_top["books"]] + \
          [(np.asarray(b["polygon"]) + [0, off]).tolist() for b in ann_bottom["books"]]
    m = match_detections([s.quad for s in det.spines], gts, img.shape)
    assert len(m) >= 0.8 * len(gts)


# ---------------------------------------------------------------- text regions
def test_merge_words_prefers_the_complete_reading():
    a = [("BETT", 80.0, (382, 288, 40, 23)), ("ANY", 90.0, (425, 288, 40, 23))]
    b = [("BETTANY", 95.0, (382, 288, 83, 23))]
    assert [w[0] for w in upright_text.merge_words([a, b])] == ["BETTANY"]
    # a confident fragment does not replace a complete word
    c = [("ISTAN", 96.0, (396, 352, 167, 43))]
    d = [("IST", 99.0, (396, 352, 100, 43))]
    assert [w[0] for w in upright_text.merge_words([c, d])] == ["ISTAN"]


def test_grouping_and_reading_order_of_a_leaning_cover():
    words = [("HIKAYESI", 90.0, (599, 390, 154, 26)), ("ISTAN", 96.0, (396, 352, 167, 43)),
             ("HUGHES", 94.0, (513, 275, 106, 22)), ("UC", 93.0, (406, 412, 42, 27)),
             ("BUL", 95.0, (570, 345, 100, 44)), ("BETTANY", 90.0, (382, 288, 115, 23)),
             ("SEHRIN", 94.0, (463, 407, 118, 30)),
             ("ALFA", 90.0, (1400, 300, 80, 30))]               # a word on another book
    groups = upright_text.group_words([w[2] for w in words], gap=1.5)
    assert sorted(len(g) for g in groups) == [1, 7]
    cover = next(g for g in groups if len(g) == 7)
    text = " ".join(w[0] for w in upright_text.reading_order([words[i] for i in cover]))
    assert text == "BETTANY HUGHES ISTAN BUL UC SEHRIN HIKAYESI"


def test_a_boundary_between_words_separates_them():
    boxes = [(100, 100, 80, 30), (190, 100, 80, 30)]
    assert len(upright_text.group_words(boxes, 1.5)) == 1
    assert len(upright_text.group_words(boxes, 1.5, separated=lambda i, j: True)) == 2


# ---------------------------------------------------------------- end to end
@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")
def test_face_out_cover_is_found_and_highlighted():
    # seed 11: no spine on this shelf has the title of the cover
    shelf, _ = make_sample(seed=11, d=Degradation())
    h = shelf.shape[0]
    cover_w = int(0.62 * h)
    panel = Image.new("RGB", (cover_w + 80, h), (22, 38, 60))            # same dark wood (BGR->RGB)
    draw = ImageDraw.Draw(panel)
    x0, y0, x1, y1 = 40, int(0.12 * h), 40 + cover_w, h - 30
    draw.rectangle((x0, y0, x1, y1), fill=(235, 230, 215), outline=(20, 20, 20), width=4)
    font = ImageFont.truetype(_fonts()[0], 64)
    for i, line in enumerate(["DIGITAL IMAGE", "PROCESSING"]):
        draw.text((x0 + 40, y0 + 80 + 90 * i), line, font=font, fill=(25, 25, 30))
    small = ImageFont.truetype(_fonts()[0], 36)
    draw.text((x0 + 40, y0 + 330), "GONZALEZ WOODS", font=small, fill=(120, 20, 20))
    img = np.hstack([shelf, np.array(panel)[..., ::-1]])
    cover = (shelf.shape[1] + x0, y0, shelf.shape[1] + x1, y1)

    res = BookFinder(Config(backend="opencv")).find(img, "Digital Image Processing")
    assert res["found"] and res["best"]["kind"] == "text"
    assert "PROCESSING" in res["best"]["text"]
    # the highlighted box lies on the cover
    cx, cy = np.mean(res["best"]["quad"], axis=0)
    assert cover[0] <= cx <= cover[2] and cover[1] <= cy <= cover[3]
