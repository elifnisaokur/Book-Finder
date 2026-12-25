# Vision-Based Book Finder

**Book Spine Detection, Enhancement and OCR-Based Recognition from Bookshelf Images**
CENG471 – Introduction to Image Processing, 2026–2027 Fall — term project (individual)

Given a photo of a bookshelf and a title typed by the user, the system finds the
shelf rows and the book spines, rectifies and enhances each spine, reads it with
OCR, also reads horizontal text (titles of books standing face-out), matches
everything against the query and highlights the matches on the original photo.

```
photo ─► preprocess ─► shelf rows + spines ─► rectification ─► text enhancement ─► OCR ─► matching ─► highlight
         gray, resize   deskew (Sobel           homography,      median, CLAHE,       Tesseract  Levenshtein
         Gaussian       histogram), row and     bilinear         unsharp, Otsu,
                        column edge profiles    interpolation    negative
           └─► upright photo ─► Tesseract (sparse text) ─► word grouping ─► face-out cover titles ─┘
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
pytest                                                 # 30 tests
```

## Usage

```bash
# find a book
python scripts/find_book.py --image data/real/2.jpeg --query "Istanbul Uc Sehrin Hikayesi" --out outputs/demo

# synthetic data for controlled experiments (10 degradation conditions, 30 images)
python scripts/make_synthetic_shelf.py --out data/synthetic --n 3 --sweep

# evaluation (precision/recall of spines, title CER, top-1/top-3 retrieval, time)
python scripts/evaluate.py --data data/synthetic --out outputs/eval_synthetic

# annotate a real photo (opens an OpenCV window, needs a display), then evaluate it
python scripts/annotate.py data/real/2.jpeg
python scripts/evaluate.py --data data/real --out outputs/eval_real
```

`--out` receives `result.png`, `result.json` and every intermediate stage
(`01_gray` … `08_segmentation`, tilt histogram, shelf rows, column profiles,
`09_upright_text` with the horizontal text regions, and one montage per spine
under `spines/`) — these are the figures for the report and the demo.

### Web interface (Streamlit)

```powershell
# from the repository root (works in Windows PowerShell as well as bash)
python -m streamlit run app.py
```

The browser opens at <http://localhost:8501>. Upload a shelf photo, type a title and
press **Search**: the original photo and `result.png` are shown side by side, followed by
the stage timings and one tab per pipeline step (preprocessing, tilt histogram, shelf
rows, column profile, spine segmentation, per-spine enhancement, upright text, OCR
ranking). Backend, contrast method, binarization and upright-text OCR can be changed in
the sidebar. Images fit the column width and at most a share of the window height
(sidebar → *Display*), so they shrink with the browser window. Every run is saved
under `outputs/app/<timestamp>_*/` with the same files as `--out` above.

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
report_check.py        extra tables of the report (synthetic images)
real_photo_check.py    tables of the report for the bookshelf photo
report_figures.py      figures of the report
app.py                 Streamlit web interface (step-by-step view of the pipeline)
tests/                 scratch-vs-OpenCV tests, matching tests, end-to-end test
docs/                  ALGORITHMS.md (algorithm guide), ROADMAP.md, LITERATURE.md
data/                  see data/README.md
```

## Environment used for development
Windows, Python 3.13.4, NumPy 2.5.5, OpenCV 5.1.0, Streamlit 1.67.0, pytesseract 0.3.13,
Tesseract with the eng and tur language data.

## References
See `docs/LITERATURE.md`.
