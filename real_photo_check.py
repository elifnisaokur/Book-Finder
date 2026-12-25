"""Extra measurements on the bookshop photograph (Tables 11 and 12 of the report).

Place in the repository root and run:
    python real_photo_check.py --out outputs/real_check

One analysis per condition; every query is ranked against that analysis.
The project code in src/ is imported unchanged.
"""
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import cv2
import numpy as np
from bookfinder.config import Config
from bookfinder.finder import BookFinder
from bookfinder.pipeline import localize
from bookfinder.synthetic import Degradation, degrade

# Book outlines marked by hand on the 1148 x 2040 photo (two copies of a title share one outline).
BOOKS = {
    "İstanbul Üç Şehrin Hikâyesi": [[145, 595], [888, 615], [800, 1485], [228, 1475]],
    "İstanbul'da Yaşama Sanatı": [[745, 1612], [1148, 1620], [1148, 2040], [728, 2040]],
    "Bizans Devrinde Boğaziçi": [[920, 670], [1052, 675], [935, 1522], [832, 1520]],
    "Eski İstanbul": [[1055, 673], [1118, 675], [985, 1525], [936, 1522]],
    "Ayasofya'nın Gizli Tarihi": [[1120, 668], [1148, 668], [1148, 1528], [985, 1520]],
    "Osman Cemal Kaygılı": [[230, 1605], [342, 1608], [370, 2040], [262, 2040]],
    "İstanbul Perili Köşkler Kent Rehberi": [[342, 1608], [447, 1610], [455, 2040], [368, 2040]],
    "Dört İstanbul": [[450, 1612], [520, 1614], [525, 2040], [455, 2040]],
    "Edmondo de Amicis İstanbul": [[520, 1614], [606, 1614], [601, 2040], [522, 2040]],
    "Konstantiniyye": [[607, 1614], [704, 1614], [685, 2040], [601, 2040]],
    "Yaşadığımız Şehir": [[705, 1614], [742, 1614], [726, 2040], [684, 2040]],
}
ABSENT = ["Moby Dick", "Suç ve Ceza", "Sefiller", "Kürk Mantolu Madonna", "İnce Memed", "Tutunamayanlar",
          "Beyaz Kale", "Simyacı", "Çalıkuşu", "Saatleri Ayarlama Enstitüsü", "İstanbul Hatırası"]
RUNS = {
    "original": (Degradation(), {}),
    "uneven": (Degradation(illum_strength=0.5), {}),
    "dark": (Degradation(gamma=2.2, illum_strength=0.3), {}),
    "noise_15": (Degradation(noise_sigma=15), {}),
    "noise_30": (Degradation(noise_sigma=30), {}),
    "blur_1.5": (Degradation(blur_sigma=1.5), {}),
    "blur_3": (Degradation(blur_sigma=3), {}),
    "original_gray_only": (Degradation(), {"binarize": False}),
    "original_no_contrast": (Degradation(), {"enhancement": "none"}),
}


def inside(poly, quad):
    c = np.asarray(quad, float).mean(axis=0)
    return cv2.pointPolygonTest(np.float32(poly), (float(c[0]), float(c[1])), False) >= 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--out", default="outputs/real_check")
    a = ap.parse_args()
    path = Path(a.image) if a.image else ROOT / "data/real/2.jpeg"
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, (deg, over) in RUNS.items():
        photo, _ = degrade(img, [], deg, np.random.default_rng(1000))
        cv2.imwrite(str(out / f"{name}_input.jpg"), photo)
        cfg = Config(**over)
        t0 = time.perf_counter()
        an = BookFinder(cfg).analyze(photo)
        rows = []
        for title in list(BOOKS) + ABSENT:
            rk = BookFinder(cfg).query(an, title)
            sp = max([r["score"] for r in rk if r["kind"] == "spine"], default=0)
            b = rk[0]
            ok = title in BOOKS and inside(BOOKS[title], an.quad(b))
            rows.append({"title": title, "present": title in BOOKS, "spine_score": round(sp, 3),
                         "score": round(b["score"], 3), "label": b["label"], "text": b["text"],
                         "right_place": bool(ok), "shown": b["score"] >= cfg.match_threshold})
        pres, abs_ = [r for r in rows if r["present"]], [r for r in rows if not r["present"]]
        s = {"tilt": an.tilt_deg, "rows": len(an.detection.rows), "spines": len(an.spines),
             "regions": len(an.texts.regions),
             "top1": sum(r["right_place"] for r in pres),
             "correct_shown": sum(r["right_place"] and r["shown"] for r in pres),
             "wrong_shown": sum(r["shown"] and not r["right_place"] for r in pres),
             "false_alarms": sum(r["shown"] for r in abs_), "seconds": round(time.perf_counter() - t0, 1)}
        report[name] = {"summary": s, "queries": rows}
        cv2.imwrite(str(out / f"{name}_segmentation.png"),
                    localize.draw_segmentation(photo, [r.spine for r in an.spines], an.detection.row_quads))
        print(name, s, flush=True)
        for r in rows:
            if r["shown"] or r["right_place"]:
                print("   ", r["title"], r["score"], r["label"], "OK" if r["right_place"] else "WRONG", "| spine", r["spine_score"], "|", r["text"][:50])
    (out / "real_check.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
