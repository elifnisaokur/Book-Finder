"""BookFinder: runs all stages and records timings + intermediate results.

analyze(image)        query independent: detection, rectification, enhancement, OCR
query(analysis, q)    cheap: ranks the already recognised spines and text regions
This split lets the evaluation script ask many titles per photo without
re-running OCR.

Candidates of two kinds are ranked together:
  spine   a detected spine, read along the spine (stages 2-5)
  text    a region of horizontal text in the upright photo, e.g. the title on a
          face-out cover (stage 5b)
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import viz
from .config import Config
from .ip.backends import get_ops
from .pipeline import (localize, matching, ocr, preprocess, rectification, spine_detection,
                       text_enhance, upright_text)

MAX_HIGHLIGHTS = 8      # matching candidates drawn on the result image (the best one included)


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
    texts: object = None               # upright_text.UprightText, None if disabled

    def quad(self, cand: dict) -> np.ndarray:
        """Quad (original image coords) of a ranking entry."""
        if cand["kind"] == "spine":
            return self.spines[cand["index"]].spine.quad
        return self.texts.regions[cand["index"]].quad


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

        t_rect = t_enh = 0.0
        enhanced_all = []
        for sp in det.spines:
            t0 = time.perf_counter()
            strip = rectification.rectify_spine(prep.gray_full, sp.quad, cfg, ops)
            oriented = rectification.reading_orientations(strip)
            t_rect += time.perf_counter() - t0

            t0 = time.perf_counter()
            enhanced_all.append({k: text_enhance.enhance_for_ocr(v, cfg, ops) for k, v in oriented.items()})
            t_enh += time.perf_counter() - t0

        # OCR: every spine is independent, so several Tesseract processes run at
        # the same time. The results come back in spine order and are the same
        # as with sequential OCR; only the wall-clock time changes.
        t0 = time.perf_counter()
        ocr_results = _ocr_parallel(enhanced_all, cfg)
        t_ocr = time.perf_counter() - t0
        results = [SpineResult(spine=sp, ocr=res, enhanced=enh)
                   for sp, res, enh in zip(det.spines, ocr_results, enhanced_all)]
        t.update(rectification=t_rect, enhancement=t_enh, ocr=t_ocr)

        texts = None
        if cfg.upright_text:
            t0 = time.perf_counter()
            texts = upright_text.read_upright_text(prep.gray_full, det, cfg, ops)
            t["upright_ocr"] = time.perf_counter() - t0
        t["total"] = sum(t.values())

        an = Analysis(image_shape=img_bgr.shape, tilt_deg=det.tilt_deg, spines=results,
                      timings=t, prep=prep, detection=det, texts=texts)
        if debug_dir is not None:
            self._save_debug(Path(debug_dir), img_bgr, an)
        return an

    # ------------------------------------------------------------------
    def query(self, an: Analysis, title: str) -> list[dict]:
        ranking = []
        for r in an.spines:
            s = matching.match_score(title, r.ocr.text)
            ranking.append({"kind": "spine", "index": r.spine.index, "spine": r.spine.index,
                            "label": f"#{r.spine.index}", "text": r.ocr.text, **s})
        for reg in (an.texts.regions if an.texts else []):
            s = matching.match_score(title, reg.text)
            ranking.append({"kind": "text", "index": reg.index, "spine": None,
                            "label": f"T{reg.index}", "text": reg.text, **s})
        # ties (a short query contained in several titles): the candidate whose
        # whole text is closest to the query comes first
        ranking.sort(key=lambda d: (d["score"], d["full"]), reverse=True)
        return ranking

    def find(self, img_bgr: np.ndarray, title: str, out_dir: str | Path | None = None) -> dict:
        an = self.analyze(img_bgr, debug_dir=out_dir)
        t0 = time.perf_counter()
        ranking = self.query(an, title)
        an.timings["matching"] = time.perf_counter() - t0
        matches = [r for r in ranking if r["score"] >= self.cfg.match_threshold]
        best = matches[0] if matches else None
        highlights = [{"quad": an.quad(r), "best": i == 0,
                       "label": f"{title} ({r['score']:.2f})" if i == 0 else f"{r['score']:.2f}"}
                      for i, r in enumerate(matches[:MAX_HIGHLIGHTS])]
        spines = [r.spine for r in an.spines]
        result_img = localize.draw_result(img_bgr, spines, highlights)
        keys = ("kind", "index", "label", "score", "text")
        summary = [{**{k: r[k] for k in keys}, "quad": an.quad(r).round(1).tolist()} for r in matches]
        result = {"query": title, "found": best is not None,
                  "best": summary[0] if summary else None,
                  # index of the best spine; None if not found or if the best match is a text region
                  "best_spine": best["spine"] if best else None,
                  "matches": summary,                       # every candidate >= match_threshold
                  "tilt_deg": an.tilt_deg, "num_spines": len(spines),
                  "num_rows": len(an.detection.rows),
                  "num_text_regions": len(an.texts.regions) if an.texts else 0,
                  "ranking": ranking, "timings_s": an.timings,
                  "config": self.cfg.to_dict()}
        if out_dir is not None:
            out = Path(out_dir)
            viz.save_image(out / "result.png", result_img)
            (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False,
                                                         default=_json_default), encoding="utf-8")
        result["image"] = result_img
        return result

    # ------------------------------------------------------------------
    def _save_debug(self, out: Path, img_bgr, an: Analysis) -> None:
        out.mkdir(parents=True, exist_ok=True)
        det = an.detection
        for k, v in an.prep.stages.items():
            viz.save_image(out / f"{k}.png", v)
        for k, v in det.stages.items():
            viz.save_image(out / f"{k}.png", v)
        viz.plot_tilt_histogram(out / "04b_tilt_histogram.png", det.plots["tilt"])
        viz.plot_rows(out / "07a_rows.png", det.plots["rows"], det.stages["04_deskewed"])
        viz.plot_profile(out / "07b_profile.png", det.plots["profile"], det.stages["04_deskewed"])
        viz.save_image(out / "08_segmentation.png",
                       localize.draw_segmentation(img_bgr, [r.spine for r in an.spines], det.row_quads))
        if an.texts is not None:
            viz.save_image(out / "09_upright_text.png", localize.draw_text_regions(an.texts))
        sp_dir = out / "spines"
        for r in an.spines:
            ori = r.ocr.orientation or "cw"
            viz.spine_montage(sp_dir / f"spine_{r.spine.index:02d}.png", r.enhanced[ori],
                              f"#{r.spine.index} [{ori}/{r.ocr.variant}] OCR: {r.ocr.text[:60]!r}")


def _ocr_parallel(enhanced_all: list, cfg: Config) -> list:
    """ocr.recognize for every spine, `cfg.ocr_workers` at a time.

    Each pytesseract call starts its own tesseract process, so Python threads
    are enough for real parallelism. OMP_THREAD_LIMIT=1 stops each process from
    starting several threads of its own, which would make them compete for the
    same CPU cores.
    """
    workers = cfg.ocr_workers or os.cpu_count() or 1
    workers = max(1, min(workers, len(enhanced_all)))
    if workers == 1:
        return [ocr.recognize(e, cfg) for e in enhanced_all]
    old = os.environ.get("OMP_THREAD_LIMIT")
    os.environ["OMP_THREAD_LIMIT"] = "1"
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda e: ocr.recognize(e, cfg), enhanced_all))
    finally:
        if old is None:
            os.environ.pop("OMP_THREAD_LIMIT", None)
        else:
            os.environ["OMP_THREAD_LIMIT"] = old


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
