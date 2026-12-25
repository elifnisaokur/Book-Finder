"""Evaluate the system on a folder of images with JSON annotations.

    python scripts/evaluate.py --data data/synthetic --out outputs/eval_synthetic
    python scripts/evaluate.py --data data/real --out outputs/eval_real --backend opencv

Every <name>.json next to an image must contain
    {"image": "<name>.jpg", "books": [{"title": ..., "author": ..., "polygon": [[x,y]*4]}]}
(use scripts/annotate.py to create them for real photos). Sub-folders are
evaluated separately, so a folder per test condition gives a per-condition table.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import _path  # noqa: F401
import cv2
import numpy as np

from bookfinder.config import Config
from bookfinder.evaluation import match_detections, title_cer
from bookfinder.finder import BookFinder


def _hit(an, cand, gi, m, gt_poly) -> bool:
    """Does a ranking entry point at ground-truth book gi?
    spine: it is the detection matched to gi (IoU >= 0.5);
    text region (face-out cover): its centre lies inside the ground-truth polygon."""
    if cand["kind"] == "spine":
        return gi in m and m[gi] == cand["index"]
    cx, cy = an.quad(cand).mean(axis=0)
    return cv2.pointPolygonTest(np.asarray(gt_poly, np.float32), (float(cx), float(cy)), False) >= 0


def evaluate_image(finder, img_path, ann, k_list=(1, 3)):
    img = cv2.imread(str(img_path))
    an = finder.analyze(img)
    quads = [r.spine.quad for r in an.spines]
    gts = [np.asarray(b["polygon"]) for b in ann["books"]]
    m = match_detections(quads, gts, img.shape)            # gt index -> det index

    row = {"image": img_path.name, "n_gt": len(gts), "n_det": len(quads), "tp": len(m),
           "tilt_est": an.tilt_deg, **{f"t_{k}": v for k, v in an.timings.items()}}
    cers, succ = [], {k: 0 for k in k_list}
    for gi, book in enumerate(ann["books"]):
        if gi in m:
            cers.append(title_cer(book["title"], an.spines[m[gi]].ocr.text))
        ranking = finder.query(an, book["title"])
        for k in k_list:
            if ranking and ranking[0]["score"] > 0 and any(_hit(an, r, gi, m, gts[gi]) for r in ranking[:k]):
                succ[k] += 1
    row["cer_mean"] = float(np.mean(cers)) if cers else float("nan")
    for k in k_list:
        row[f"top{k}"] = succ[k]
    return row


def summarize(rows):
    n_gt = sum(r["n_gt"] for r in rows)
    n_det = sum(r["n_det"] for r in rows)
    tp = sum(r["tp"] for r in rows)
    cer = [r["cer_mean"] for r in rows if not np.isnan(r["cer_mean"])]
    return {"images": len(rows), "books": n_gt,
            "precision": tp / n_det if n_det else 0.0,
            "recall": tp / n_gt if n_gt else 0.0,
            "title_CER": float(np.mean(cer)) if cer else float("nan"),
            "top1": sum(r["top1"] for r in rows) / n_gt,
            "top3": sum(r["top3"] for r in rows) / n_gt,
            "time_s": float(np.mean([r["t_total"] for r in rows]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="outputs/eval")
    ap.add_argument("--backend", default="scratch")
    ap.add_argument("--enhancement", default="clahe")
    ap.add_argument("--no-binarize", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="max images per condition (0 = all)")
    args = ap.parse_args()

    cfg = Config(backend=args.backend, enhancement=args.enhancement, binarize=not args.no_binarize)
    finder = BookFinder(cfg)
    groups = defaultdict(list)
    for ann_path in sorted(Path(args.data).rglob("*.json")):
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        img_path = ann_path.parent / ann.get("image", ann_path.stem + ".jpg")
        cond = ann_path.parent.relative_to(args.data).as_posix() or "."
        if args.limit and len(groups[cond]) >= args.limit:
            continue
        row = evaluate_image(finder, img_path, ann)
        row["condition"] = cond
        groups[cond].append(row)
        print(f"[{cond}] {row['image']}: det {row['tp']}/{row['n_gt']} (of {row['n_det']}), "
              f"top1 {row['top1']}/{row['n_gt']}, CER {row['cer_mean']:.2f}, {row['t_total']:.1f}s")

    if not groups:
        raise SystemExit(f"no annotation files (*.json) in {args.data}; "
                         "create them with scripts/annotate.py")

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    all_rows = [r for rows in groups.values() for r in rows]
    with open(out / "per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)

    summary = {c: summarize(rows) for c, rows in groups.items()}
    summary["ALL"] = summarize(all_rows)
    summary["_config"] = cfg.to_dict()
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = ["| condition | images | books | precision | recall | title CER | top-1 | top-3 | time (s) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for c, s in summary.items():
        if c.startswith("_"):
            continue
        lines.append(f"| {c} | {s['images']} | {s['books']} | {s['precision']:.2f} | {s['recall']:.2f} | "
                     f"{s['title_CER']:.2f} | {s['top1']:.2f} | {s['top3']:.2f} | {s['time_s']:.1f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
