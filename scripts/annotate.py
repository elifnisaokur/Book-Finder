"""Minimal annotation tool for real bookshelf photos (opens an OpenCV window, needs a display).

    python scripts/annotate.py data/real/shelf01.jpg

For every book: click its 4 spine corners (top-left, top-right, bottom-right,
bottom-left), then type the title and author in the terminal.
Keys in the image window:  u = undo last book,  s = save,  q = save and quit.
Writes data/real/shelf01.json in the format expected by scripts/evaluate.py.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

MAX_SIDE = 1200


def main():
    img_path = Path(sys.argv[1])
    img = cv2.imread(str(img_path))
    if img is None:
        raise SystemExit(f"cannot read {img_path}")
    ann_path = img_path.with_suffix(".json")
    books = json.loads(ann_path.read_text(encoding="utf-8"))["books"] if ann_path.exists() else []

    s = min(1.0, MAX_SIDE / max(img.shape[:2]))
    view = cv2.resize(img, None, fx=s, fy=s)
    clicks = []

    def redraw():
        canvas = view.copy()
        for b in books:
            p = (np.array(b["polygon"]) * s).astype(np.int32)
            cv2.polylines(canvas, [p], True, (0, 255, 0), 2)
            cv2.putText(canvas, b["title"][:20], tuple(p[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        for c in clicks:
            cv2.circle(canvas, c, 4, (0, 0, 255), -1)
        cv2.imshow("annotate", canvas)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x, y))
            redraw()
            if len(clicks) == 4:
                title = input("title : ").strip()
                author = input("author: ").strip()
                books.append({"title": title, "author": author,
                              "polygon": (np.array(clicks, float) / s).round(1).tolist()})
                clicks.clear()
                redraw()

    def save():
        ann_path.write_text(json.dumps({"image": img_path.name, "synthetic": False, "books": books},
                                       indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {len(books)} books -> {ann_path}")

    cv2.namedWindow("annotate")
    cv2.setMouseCallback("annotate", on_mouse)
    redraw()
    while True:
        k = cv2.waitKey(50) & 0xFF
        if k == ord("u") and books:
            books.pop(); redraw()
        elif k == ord("s"):
            save()
        elif k == ord("q"):
            save(); break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
