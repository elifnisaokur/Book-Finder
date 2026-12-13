# Roadmap

## Status (v1 — 27.11.2026)
- [x] From-scratch IP library (`ip/`) + 17 unit tests against OpenCV
- [x] End-to-end working system: detection → rectification → enhancement → OCR → matching → highlighting
- [x] Synthetic data generator (10 degradation conditions) and evaluation script
- [x] Annotation tool (`scripts/annotate.py`)
- [ ] **Real photo dataset** ← most urgent task (protocol below)

## Status (v1.2 — 12.12.2026)
- [x] **Photos with several shelves:** shelf rows are found from the row profile of the long lines
  (hysteresis threshold); the column profile and spine segmentation run separately in each row.
  Spines no longer cross shelf boards.
  (Previous bug: single-row assumption → spine boxes cutting through three shelves top to bottom.)
- [x] **Face-out books (covers):** upright OCR of the whole deskewed photo (psm 11); words are grouped
  into regions if they are in the same shelf row and no spine boundary lies between them.
  Spines and text regions are ranked together; the result box sits on the cover text.
- [x] On ties the whole-title similarity (`full`) wins; every candidate above the threshold is
  highlighted (best in green, others in yellow).
- [x] Streamlit interface (`app.py`), UTF-8 in `result.json` and annotation files.

Synthetic sweep (3 images × 10 conditions, **OpenCV backend**, v1.1 → v1.2):

| | precision | recall | CER | top-1 | top-3 | time (s) |
|---|---|---|---|---|---|---|
| v1.1 | 0.96 | 0.97 | 0.14 | 307/360 (0.853) | 311/360 | 23.8 |
| v1.2 | 0.96 | 0.97 | 0.14 | 305/360 (0.847) | 311/360 | 25.6 |

Detection and spine OCR are identical on all 30 images. The −2 in top-1 comes only from ties far
below the threshold (0.55) (scores 0.29–0.30, broken OCR under noise/blur): v1.1 broke ties by
spine order, which happened to favour #0. The extra time ≈ upright OCR (mean 2.8 s; the two
evaluations ran in parallel, so read the times as relative, not absolute).
The synthetic shelves contain no face-out books; this feature was tested with
`tests/test_rows_and_covers.py` and with real photos.

### Synthetic results (3 images × 12 books / condition, scratch backend)

v1.1 = after the colour-gradient fix (28.11.2026). In parentheses: v1.

| condition | precision | recall | title CER | top-1 | time (s) |
|---|---|---|---|---|---|
| clean | 1.00 (0.97) | 1.00 (0.94) | 0.02 | 1.00 (0.94) | 7.2 |
| tilt 5° / 12° | 1.00 / 0.95 | 1.00 / 1.00 | 0.00 / 0.00 | 1.00 / 1.00 | ~8 |
| illum 0.5 | 0.90 | 1.00 | 0.00 | 1.00 (0.94) | 8.5 |
| dark gamma | 0.95 | 0.97 | 0.00 | 0.97 (0.92) | 7.8 |
| noise σ=15 / 30 | 1.00 / 1.00 | 1.00 / 1.00 | 0.07 / 0.44 | 0.94 / 0.61 | 9 / 19 |
| blur σ=1.5 / 3 | 0.85 / 0.84 | 0.94 / 0.86 | 0.09 / 0.50 | 0.86 / 0.42 | ~7 |
| combined | 0.88 | 0.97 | 0.11 | 0.89 (0.69) | 12.2 |
| **ALL** | **0.93 (0.87)** | **0.97 (0.87)** | 0.12 | **0.87 (0.79)** | 9.4 |

Observations (for the report):
- **Blur is the weakest point:** at σ=3 OCR collapses (CER 0.59). → Experiment: larger unsharp `k` / Laplacian sharpening.
- **Noise triples the OCR time** (Tesseract treats noise as text and works on it). → Experiment: 5×5 median, Gaussian before Otsu.
- **Neighbouring books with different colours but the same brightness** could not be told apart in the gray image → solved with the colour gradient (v1.1).
- **Neighbouring books with the same colour** can be merged by mistake in the dominant-colour merge.
- The remaining weakness is no longer detection but **OCR**: at noise σ=30 and blur σ=3 the books are found but cannot be read.
- Time: OCR ≈ 75%. Scratch detection 1.35 s, OpenCV 0.30 s.

Synthetic data is only for controlled experiments; the main results must be reported on real photos.

---

## Real data collection protocol
Target: **at least 30–40 photos**, each with 8–20 books.

| Group | Count | Description |
|---|---|---|
| normal | 10 | frontal, good light, books upright |
| angle | 6 | shot ~15°–30° from the side / from below (perspective) |
| tilt | 4 | hold the phone tilted 5°–15° on purpose |
| light | 6 | dim room, lamp from one side, against a window (glare) |
| leaning books | 4 | books leaning against each other |
| hard | 4–6 | thin books, same-colour series, a shelf with books lying flat |

Rules:
- Record the resolution (phone model + MP). Do not modify the original JPG; put it under `data/real/<group>/`.
- For each photo, enter 4 corners + title + author with `python scripts/annotate.py data/real/<group>/<name>.jpg`.
- Personal books or library shelves (with permission) are fine; no human faces in the photos.
- Mix Turkish and English books (tests the OCR language support).

Ready-made dataset option: Llabrés et al. (2024) published annotated shelf images from a
public library in Barcelona (see `LITERATURE.md`). If the licence allows, it can be used as a
second evaluation set.

---

## Planned improvements (as topics are covered in the lectures)

| Upcoming lecture topic | Counterpart in the project | Comparison experiment |
|---|---|---|
| Frequency domain (DFT, low/high-pass) | FFT spectrum for orientation estimation; high-pass / homomorphic filter for blur (illumination: f = i·r) | Sobel histogram vs. FFT orientation |
| Morphology (erosion, dilation, opening, closing) | **opening** with a vertical structuring element for long lines; noise cleanup in binary text | box+threshold vs. opening |
| Edge detection (Canny) + Hough transform | **v2 spine detection**: line segments, a separate line for each boundary of leaning books | v1 profile vs. v2 Hough (P/R/IoU) |
| Segmentation (adaptive threshold, region growing) | adaptive threshold instead of Otsu | Otsu vs. adaptive (CER) |
| Colour image processing (HSV) | HSV hue instead of RGB for the dominant colour | RGB vs. HSV merge errors |

Other: ~~find shelf boards in photos with several shelves via a horizontal profile and process each
shelf separately~~ (v1.2); books lying flat (stacked horizontally) (Yu et al. 2015) — their text
can be read by the upright OCR of v1.2, but the box covers only the text, not the whole spine.
In photos with many rows each row gets fewer pixels, so `--work-height` should be increased
(two-row synthetic test: 900 px → recall 0.71, 1800 px → 1.00).

## Experiment list for the report
1. Degradation conditions table (synthetic + real groups) — `scripts/evaluate.py`
2. Enhancement method comparison: `--enhancement none|stretch|equalize|clahe` and `--no-binarize`
3. Detection: v1 (profile) vs. v2 (Hough)
4. Backend: scratch vs. OpenCV (time + output differences)
5. Error analysis with the intermediate outputs of failed examples (`outputs/<run>/spines/`)

## Suggested schedule
| Week | Task |
|---|---|
| 1 (now) | Real photos + annotation; run v1 on real data |
| 2 | Error analysis, enhancement experiments; draft of the literature section |
| 3 | v2 detection after the Canny/Hough & morphology lectures |
| 4 | All experiments, tables, figures |
| 5 | Report (≥15 pages) + presentation + live demo rehearsal |
