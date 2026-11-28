"""BookFinder: runs all stages and records timings + intermediate results.

analyze(image)        query independent: detection, rectification, enhancement, OCR
query(analysis, q)    cheap: ranks the already recognised spines for a title
This split lets the evaluation script ask many titles per photo without
re-running OCR.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import viz
from .config import Config
from .ip.backends import get_ops
from .pipeline import localize, matching, ocr, preprocess, rectification, spine_detection, text_enhance


@dataclass
class SpineResult:
    spine: spine_detection.Spine
    ocr: ocr.OcrResult
    enhanced: dict


@dataclass
class Analysis:
    image_shape: tuple
    tilt_deg: float
    spines: list                       # list[SpineResult]
    timings: dict = field(default_factory=dict)
    prep: object = None
    detection: object = None


class BookFinder:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        self.ops = get_ops(self.cfg.backend)

    # ------------------------------------------------------------------
    def analyze(self, img_bgr: np.ndarray, debug_dir: str | Path | None = None) -> Analysis:
        cfg, ops, t = self.cfg, self.ops, {}

        t0 = time.perf_counter()
        prep = preprocess.preprocess(img_bgr, cfg, ops)
        t["preprocess"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        det = spine_detection.detect_spines(prep.work, prep.work_color, prep.scale, cfg, ops)
        t["detection"] = time.perf_counter() - t0

        t_rect = t_enh = t_ocr = 0.0
        results = []
        for sp in det.spines:
            t0 = time.perf_counter()
            strip = rectification.rectify_spine(prep.gray_full, sp.quad, cfg, ops)
            oriented = rectification.reading_orientations(strip)
            t_rect += time.perf_counter() - t0

            t0 = time.perf_counter()
            enhanced = {k: text_enhance.enhance_for_ocr(v, cfg, ops) for k, v in oriented.items()}
            t_enh += time.perf_counter() - t0

            t0 = time.perf_counter()
            res = ocr.recognize(enhanced, cfg)
            t_ocr += time.perf_counter() - t0
            results.append(SpineResult(spine=sp, ocr=res, enhanced=enhanced))
        t.update(rectification=t_rect, enhancement=t_enh, ocr=t_ocr)
        t["total"] = sum(t.values())

        an = Analysis(image_shape=img_bgr.shape, tilt_deg=det.tilt_deg, spines=results,
                      timings=t, prep=prep, detection=det)
        if debug_dir is not None:
            self._save_debug(Path(debug_dir), img_bgr, an)
        return an

    # ------------------------------------------------------------------
    def query(self, an: Analysis, title: str) -> list[dict]:
        ranking = []
        for r in an.spines:
            s = matching.match_score(title, r.ocr.text)
            ranking.append({"spine": r.spine.index, "text": r.ocr.text, **s})
        ranking.sort(key=lambda d: d["score"], reverse=True)
        return ranking

    def find(self, img_bgr: np.ndarray, title: str, out_dir: str | Path | None = None) -> dict:
        an = self.analyze(img_bgr, debug_dir=out_dir)
        t0 = time.perf_counter()
        ranking = self.query(an, title)
        an.timings["matching"] = time.perf_counter() - t0
        found = bool(ranking) and ranking[0]["score"] >= self.cfg.match_threshold
        best = ranking[0]["spine"] if found else None
        spines = [r.spine for r in an.spines]
        result_img = localize.draw_result(img_bgr, spines, best,
                                          f"{title} ({ranking[0]['score']:.2f})" if found else "")
        result = {"query": title, "found": found, "best_spine": best,
                  "tilt_deg": an.tilt_deg, "num_spines": len(spines),
                  "ranking": ranking, "timings_s": an.timings,
                  "config": self.cfg.to_dict()}
        if out_dir is not None:
            out = Path(out_dir)
            viz.save_image(out / "result.png", result_img)
            (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False,
                                                         default=_json_default))
        result["image"] = result_img
        return result

    # ------------------------------------------------------------------
    def _save_debug(self, out: Path, img_bgr, an: Analysis) -> None:
        out.mkdir(parents=True, exist_ok=True)
        for k, v in an.prep.stages.items():
            viz.save_image(out / f"{k}.png", v)
        for k, v in an.detection.stages.items():
            viz.save_image(out / f"{k}.png", v)
        viz.plot_tilt_histogram(out / "04b_tilt_histogram.png", an.detection.plots["tilt"])
        viz.plot_profile(out / "07b_profile.png", an.detection.plots["profile"],
                         an.detection.stages["04_deskewed"])
        viz.save_image(out / "08_segmentation.png",
                       localize.draw_segmentation(img_bgr, [r.spine for r in an.spines]))
        sp_dir = out / "spines"
        for r in an.spines:
            ori = r.ocr.orientation or "cw"
            viz.spine_montage(sp_dir / f"spine_{r.spine.index:02d}.png", r.enhanced[ori],
                              f"#{r.spine.index} [{ori}/{r.ocr.variant}] OCR: {r.ocr.text[:60]!r}")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
