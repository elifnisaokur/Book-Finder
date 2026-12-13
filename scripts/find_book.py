"""Find a book in a bookshelf photo.

Example:
    python scripts/find_book.py --image data/raw/shelf01.jpg --query "Moby Dick" --out outputs/demo
    python scripts/find_book.py --image ... --query ... --backend opencv --enhancement equalize
"""

import argparse
import time

import _path  # noqa: F401
import cv2

from bookfinder.config import Config
from bookfinder.finder import BookFinder


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--query", required=True, help="book title (and/or author) to look for")
    ap.add_argument("--out", default="outputs/run", help="folder for result + intermediate images")
    ap.add_argument("--backend", choices=["scratch", "opencv"], default="scratch")
    ap.add_argument("--enhancement", choices=["clahe", "equalize", "stretch", "none"], default="clahe")
    ap.add_argument("--no-binarize", action="store_true")
    ap.add_argument("--no-upright", action="store_true",
                    help="do not read horizontal text (face-out covers); saves 2-4 s")
    ap.add_argument("--lang", default="eng+tur")
    ap.add_argument("--work-height", type=int, default=900)
    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"cannot read {args.image}")
    cfg = Config(backend=args.backend, enhancement=args.enhancement, binarize=not args.no_binarize,
                 ocr_lang=args.lang, work_height=args.work_height, upright_text=not args.no_upright)

    t0 = time.perf_counter()
    res = BookFinder(cfg).find(img, args.query, out_dir=args.out)
    print(f"\nquery: {args.query!r}   tilt: {res['tilt_deg']:.1f} deg   shelf rows: {res['num_rows']}   "
          f"spines: {res['num_spines']}   text regions: {res['num_text_regions']}")
    print(f"{'cand':>4} {'score':>6} {'full':>5} {'part':>5} {'tok':>5}  OCR text   (#n = spine, Tn = text region)")
    for r in res["ranking"][:10]:
        print(f"{r['label']:>4} {r['score']:6.2f} {r['full']:5.2f} {r['partial']:5.2f} {r['token']:5.2f}  {r['text'][:70]}")
    if res["found"]:
        b = res["best"]
        print(f"\nFOUND {'spine' if b['kind'] == 'spine' else 'text region'} {b['label']} ({b['score']:.2f})")
        if len(res["matches"]) > 1:
            print("other matches: " + ", ".join(f"{m['label']} ({m['score']:.2f})" for m in res["matches"][1:]))
    else:
        print("\nNOT FOUND (best score below threshold)")
    print("timings (s): " + ", ".join(f"{k}={v:.2f}" for k, v in res["timings_s"].items()))
    print(f"wall time {time.perf_counter() - t0:.2f}s   outputs -> {args.out}/")


if __name__ == "__main__":
    main()
