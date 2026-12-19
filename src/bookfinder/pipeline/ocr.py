"""Stage 5 - OCR with Tesseract (external dependency, used as a black box).

Tesseract 4/5 uses an LSTM line recogniser. We do NOT implement OCR ourselves;
our contribution is everything that happens before it (finding, rectifying and
enhancing the text region) and after it (orientation choice, matching).

For each spine we try both reading orientations and keep the one with the
higher score = sum over words of (confidence/100 * number of alphanumerics).
Upside-down text produces few, low-confidence words, so this works as an
orientation classifier.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytesseract

from ..config import Config


@dataclass
class OcrResult:
    text: str = ""
    score: float = 0.0
    mean_conf: float = 0.0
    orientation: str = ""
    variant: str = ""
    words: list = field(default_factory=list)


def ocr_image(img: np.ndarray, cfg: Config) -> OcrResult:
    data = pytesseract.image_to_data(img, lang=cfg.ocr_lang, config=f"--psm {cfg.ocr_psm}",
                                     output_type=pytesseract.Output.DICT)
    words = []
    for txt, conf in zip(data["text"], data["conf"]):
        txt, conf = txt.strip(), float(conf)
        if txt and conf >= cfg.min_word_conf and any(c.isalnum() for c in txt):
            words.append((txt, conf))
    if not words:
        return OcrResult()
    score = sum(c / 100.0 * sum(ch.isalnum() for ch in t) for t, c in words)
    return OcrResult(text=" ".join(t for t, _ in words), score=score,
                     mean_conf=float(np.mean([c for _, c in words])), words=words)


def recognize(enhanced_by_orientation: dict[str, dict], cfg: Config) -> OcrResult:
    """enhanced_by_orientation: {"cw": stages, "ccw": stages} from text_enhance."""
    key = "ocr_binary" if cfg.binarize else "ocr_gray"
    best = OcrResult()
    for ori, st in enhanced_by_orientation.items():
        r = ocr_image(st[key], cfg)
        r.orientation, r.variant = ori, key
        if r.score > best.score:
            best = r
    if cfg.binarize and best.orientation:
        # second opinion on the gray image in the chosen orientation
        r = ocr_image(enhanced_by_orientation[best.orientation]["ocr_gray"], cfg)
        r.orientation, r.variant = best.orientation, "ocr_gray"
        if r.score > best.score:
            best = r
    if cfg.binarize:
        # Polarity check: the background/text decision in text_enhance is a rule
        # of thumb and can be wrong (e.g. when the spine box includes the dark gap
        # next to a light book). Read the opposite-polarity binary too and keep
        # whichever Tesseract is more confident about.
        oris = [best.orientation] if best.orientation else list(enhanced_by_orientation)
        for ori in oris:
            r = ocr_image(enhanced_by_orientation[ori]["ocr_binary_flipped"], cfg)
            r.orientation, r.variant = ori, "ocr_binary_flipped"
            if r.score > best.score:
                best = r
    return best
