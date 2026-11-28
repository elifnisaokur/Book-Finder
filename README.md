# Vision-Based Book Finder

**Book Spine Detection, Enhancement and OCR-Based Recognition from Bookshelf Images**
CENG471 – Introduction to Image Processing, 2026–2027 Fall — term project (individual)

Given a photo of a bookshelf and a title typed by the user, the system finds the
book spines, rectifies and enhances each one, reads it with OCR, matches the text
against the query and highlights the best match on the original photo.

```
photo ─► preprocess ─► spine detection ─► rectification ─► text enhancement ─► OCR ─► matching ─► highlight
         gray, resize   deskew (Sobel       homography,      median, CLAHE,       Tesseract  Levenshtein
         Gaussian       histogram),         bilinear         unsharp, Otsu,
                        edge profile        interpolation    negative
```

All image-processing operations in `src/bookfinder/ip/` are implemented **from
scratch with NumPy** and unit-tested against OpenCV. The same pipeline can run on
OpenCV (`--backend opencv`) for speed comparison. OCR is done by Tesseract
(external dependency).

## Installation

Python ≥ 3.10 and the Tesseract binary are required.

```bash
# Tesseract
#   Ubuntu:  sudo apt install tesseract-ocr tesseract-ocr-tur
#   macOS:   brew install tesseract tesseract-lang
#   Windows: https://github.com/UB-Mannheim/tesseract/wiki  (tick "Turkish" in the installer,
#            and add the install folder to PATH)
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                                                 # 23 tests
```

## Usage

```bash
# find a book
python scripts/find_book.py --image data/raw/shelf01.jpg --query "Ince Memed" --out outputs/demo

# synthetic data for controlled experiments (10 degradation conditions)
python scripts/make_synthetic_shelf.py --out data/synthetic --n 5 --sweep

# evaluation (precision/recall of spines, title CER, top-1/top-3 retrieval, time)
python scripts/evaluate.py --data data/synthetic --out outputs/eval_synthetic
python scripts/evaluate.py --data data/real --out outputs/eval_real --enhancement equalize

# annotate a real photo (opens a window; run on your own computer)
python scripts/annotate.py data/real/normal/shelf01.jpg
```

`--out` receives `result.png`, `result.json` and every intermediate stage
(`01_gray` … `08_segmentation`, tilt histogram, column profile, and one montage
per spine under `spines/`) — these are the figures for the report and the demo.

## Repository layout

```
src/bookfinder/
  config.py            all parameters (documented)
  ip/                  from-scratch image processing (color, intensity, histogram,
                       filters, geometry) + backends.py (scratch | opencv)
  pipeline/            preprocess, spine_detection, rectification, text_enhance,
                       ocr, matching, localize
  finder.py            orchestration, timings, debug output
  evaluation.py        IoU, detection matching, title CER
  synthetic.py         synthetic shelf generator with ground truth
scripts/               find_book.py, evaluate.py, make_synthetic_shelf.py, annotate.py
tests/                 scratch-vs-OpenCV tests, matching tests, end-to-end test
docs/                  ALGORITHMS_TR.md (algorithm guide), ROADMAP_TR.md, LITERATURE.md
data/                  see data/README.md
```

## Environment used for development
Python 3.13, NumPy 2.5, OpenCV 5.0, Tesseract 5.3.4 (eng+tur), Linux.

## References
See `docs/LITERATURE.md`.
