"""Per-query results on the generated shelves (Tables 8, 9 and 10 of the report).

Place in the repository root and run:
    python report_check.py --data data/synthetic --out outputs/check1
    python report_check.py --data data/synthetic --out outputs/check2 --no-binarize

Uses the same matching rules as scripts/evaluate.py, but also saves the score of the first
candidate for every query, so that the display threshold can be applied afterwards.
"""
import argparse, csv, json, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import cv2
import numpy as np
from evaluate import _hit
from bookfinder.config import Config
from bookfinder.evaluation import match_detections, title_cer
from bookfinder.finder import BookFinder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--out", default="outputs/check")
    ap.add_argument("--no-binarize", action="store_true")
    a = ap.parse_args()
    cfg = Config(binarize=not a.no_binarize)
    finder = BookFinder(cfg)
    queries, images, variants = [], [], Counter()
    for ann_path in sorted(Path(a.data).rglob("*.json")):
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        img = cv2.imread(str(ann_path.parent / ann["image"]))
        an = finder.analyze(img)
        gts = [np.asarray(b["polygon"]) for b in ann["books"]]
        m = match_detections([r.spine.quad for r in an.spines], gts, img.shape)
        cond = ann_path.parent.name
        cers = [title_cer(b["title"], an.spines[m[i]].ocr.text) for i, b in enumerate(ann["books"]) if i in m]
        variants.update(an.spines[d].ocr.variant or "none" for d in m.values())
        images.append({"condition": cond, "image": ann["image"], "labels": len(gts), "detected": len(an.spines),
                       "matched": len(m), "cer": float(np.mean(cers)) if cers else float("nan"),
                       "seconds": an.timings["total"]})
        for i, b in enumerate(ann["books"]):
            rank = finder.query(an, b["title"])
            hit = [_hit(an, r, i, m, gts[i]) for r in rank[:3]] if rank and rank[0]["score"] > 0 else []
            queries.append({"condition": cond, "image": ann["image"], "title": b["title"],
                            "score": round(rank[0]["score"], 4) if rank else 0.0, "read": rank[0]["text"] if rank else "",
                            "correct": int(bool(hit) and hit[0]), "top3": int(any(hit)),
                            "correct_shown": int(bool(hit) and hit[0] and rank[0]["score"] >= cfg.match_threshold)})
        print(cond, ann["image"], f"{len(m)}/{len(gts)}", flush=True)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("queries.csv", queries), ("images.csv", images)):
        with open(out / name, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    lines = ["| condition | P (%) | R (%) | CER | top-1 | top-3 | shown | s/image |", "|---|---|---|---|---|---|---|---|"]
    for c in list(dict.fromkeys(r["condition"] for r in images)) + ["ALL"]:
        im = [r for r in images if c in ("ALL", r["condition"])]
        q = [r for r in queries if c in ("ALL", r["condition"])]
        tp = sum(r["matched"] for r in im)
        lines.append(f"| {c} | {100 * tp / max(1, sum(r['detected'] for r in im)):.1f} | {100 * tp / sum(r['labels'] for r in im):.1f} "
                     f"| {np.nanmean([r['cer'] for r in im]):.3f} | {sum(r['correct'] for r in q)} | {sum(r['top3'] for r in q)} "
                     f"| {sum(r['correct_shown'] for r in q)} | {np.mean([r['seconds'] for r in im]):.2f} |")
    lines += ["", "| threshold | correct | wrong | no highlight |", "|---|---|---|---|"]
    for t in (0.40, 0.55, 0.70, 0.90):
        kept = [r for r in queries if r["score"] >= t]
        ok = sum(r["correct"] for r in kept)
        lines.append(f"| {t:.2f} | {ok} | {len(kept) - ok} | {len(queries) - len(kept)} |")
    lines += ["", "Selected OCR input of the matched spines: " + ", ".join(f"{k} {v}" for k, v in variants.most_common())]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
