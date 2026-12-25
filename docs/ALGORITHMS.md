# Algorithm Guide (defense preparation)

This document explains, for **every** operation in the project, what it does,
its formula, its parameters, where it lives in the code and in which lecture
week it was covered. Item 11 of the project guideline requires being able to
answer all of these questions in the presentation; the document is extended as
the project grows.

> **Core principle:** every operation under `src/bookfinder/ip/` is written
> **from scratch** with NumPy and verified against OpenCV in
> `tests/test_ip_vs_opencv.py`. With `--backend opencv` the system runs the same
> operations through OpenCV instead (for accuracy and speed comparison).
> Tesseract (OCR) is an external component; the report must state this clearly.

---

## 0. Pipeline overview

```
colour photo ──► [1] preprocessing ──► [2] shelf rows + spine detection ──► [3] geometric rectification
                   gray, downscale,      tilt estimate, Sobel, row             homography + bilinear
                   Gaussian              profile, column profile               interpolation, rot90
                     │                                                               │
                     │                                       [4] text enhancement ◄──┘
                     │                                         median, CLAHE, unsharp, Otsu, negative
                     │                                                               │
                     └──► [5b] upright text (face-out books)           [5] spine OCR ◄┘
                            rotate+scale, Tesseract psm 11,            Tesseract, ±90°
                            word grouping                                   │
                                      │                                     │
 result image ◄── [7] localization ◄── [6] matching ◄──────────────────────┘
   (green: best,                       Levenshtein; spines and text
    yellow: other matches)             regions are ranked together
```

| Stage | File | Lecture week |
|---|---|---|
| Grayscale conversion | `ip/color.py` | W3 (image formation, grayscale) |
| Point transforms (negative, gamma, stretching) | `ip/intensity.py` | W4–W6 |
| Histogram, equalization, CLAHE, Otsu | `ip/histogram.py` | W5–W7 |
| Correlation/convolution, Gaussian, median, Laplacian, unsharp, Sobel | `ip/filters.py` | W8–W9 |
| Affine/projective transforms, inverse mapping, interpolation | `ip/geometry.py` | W4 |
| Preprocessing | `pipeline/preprocess.py` | W3, W8–9 |
| Shelf rows + spine detection | `pipeline/spine_detection.py` | W5–9 (+ Hough, morphology later) |
| Rectification | `pipeline/rectification.py` | W4 |
| Text enhancement | `pipeline/text_enhance.py` | W4–W9 |
| OCR | `pipeline/ocr.py` | (external: Tesseract) |
| Upright text / face-out books | `pipeline/upright_text.py` | W4 (geometry), W5–9 (CLAHE, median) + Tesseract |
| Matching | `pipeline/matching.py` | (dynamic programming) |
| Evaluation | `evaluation.py`, `scripts/evaluate.py` | — |

---

## 1. Preprocessing (`pipeline/preprocess.py`)

### 1.1 Colour → gray  (`ip/color.py: bgr_to_gray`)
`Y = 0.299 R + 0.587 G + 0.114 B` (ITU-R BT.601).
- **Why not a plain average?** The eye is most sensitive to green and least to blue.
- **Note:** OpenCV reads images in **B, G, R** order.

### 1.2 Downscaling + anti-aliasing
The photo is downscaled to `work_height = 900` pixels. Why?
1. Detection does not need 12 MP, and it is faster.
2. Parameters given in pixels (filter lengths, minimum spine width) mean the
   same thing for every photo.

A Gaussian filter is applied **before** downscaling (`sigma = 0.5 / s`).
Sampling theorem (W3): high frequencies (fine print, wood texture) that do not
fit the new sampling interval create false patterns (aliasing). Low-pass filter
first, then sample.

The original full-resolution gray image is **kept** for OCR.

### 1.3 Noise reduction
Default `5×5` Gaussian, `σ = 1.0`. Alternative: median (`--denoise median`).

---

## 2. Filtering basics (`ip/filters.py`) — W8–W9

### 2.1 Correlation and convolution
The formula shown in the lecture is actually **correlation**:

$$g(x,y)=\sum_{s=-a}^{a}\sum_{t=-b}^{b} w(s,t)\, f(x+s,\,y+t)$$

Convolution = rotate the kernel by 180°, then correlate. For symmetric kernels
(Gaussian, box, Laplacian) the two are identical; for Sobel the sign flips.
`cv2.filter2D` also computes correlation (test: `test_correlation_matches_filter2d`).

**Implementation idea:** instead of 4 nested loops (x, y, s, t), loop only over
the kernel elements; for each (s,t) a *shifted copy of the whole image* is
multiplied by `w(s,t)` and accumulated. This reads the formula term by term and
vectorizes with NumPy. Complexity: `O(MN·mn)`.

### 2.2 Border handling
How are values `f(x+s, y+t)` outside the image defined?
`reflect101` (OpenCV default): `…c b | a b c d | c b…`.
Zero padding creates artificial darkness and false edges at the borders.

### 2.3 Separable filters
Gaussian and box kernels can be written as `w = k_y · k_xᵀ` → two 1-D passes.
Cost per pixel is `m+n` instead of `m·n` (25 → 10 for 5×5).

### 2.4 Gaussian filter
$G(x)=e^{-x^2/2\sigma^2}$, normalized to sum to 1. Kernel size
`2⌈3σ⌉+1` (±3σ, 99.7% of the area). **Note:** for `σ ≤ 0` and small kernels,
OpenCV uses fixed binomial coefficients instead of sampling the Gaussian
(documented in the tests).

### 2.5 Median filter (non-linear, order statistic)
The median of the values in the window. Removes salt-and-pepper noise and blurs
edges less than an averaging filter.

### 2.6 Laplacian and sharpening
$\nabla^2 f = f(x+1,y)+f(x-1,y)+f(x,y+1)+f(x,y-1)-4f(x,y)$,
sharpening $g = f + c\,\nabla^2 f$, with `c = -1` because the centre coefficient is negative.
The code contains only the Laplacian itself (`laplacian`); the pipeline sharpens with unsharp masking (2.7).

### 2.7 Unsharp masking / high-boost
$\text{mask} = f - G_\sigma * f$, $g = f + k\cdot\text{mask}$.
`k = 1`: unsharp masking, `k > 1`: high-boost. Used in the project to
emphasize letter edges (`unsharp_sigma=1.5`, `unsharp_amount=1.0`).

### 2.8 Sobel gradient
$g_x$ = derivative along columns, $g_y$ = derivative along rows,
$M=\sqrt{g_x^2+g_y^2}$ (or approximately $|g_x|+|g_y|$), direction $\alpha=\operatorname{atan2}(g_y,g_x)$.
**An edge is perpendicular to the gradient.**
**Watch out (likely question):** in the Gonzalez textbook `x` is the row axis;
we use the computer-vision convention (x = column), so results match
`cv2.Sobel(dx=1)` exactly.

---

## 3. Spine detection (`pipeline/spine_detection.py`) — the main contribution

**Idea:** neighbouring book spines are separated by long, parallel and (nearly)
vertical intensity edges. Text on a spine also produces edges, but those are
short and scattered.

### A. Tilt estimation (global deskew)
1. Sobel gives $g_x, g_y$, magnitude $M$, direction $\alpha$.
2. $\alpha$ and $\alpha+180°$ describe the same edge → directions are folded into `[-90°, 90°)`.
3. For strong pixels (M above the 85th percentile) a **magnitude-weighted
   orientation histogram** (±25°, 0.5° bins) is built and smoothed with a 1-D
   Gaussian; its peak = shelf tilt.
4. The image is rotated by this angle (`bound_rotation`: the canvas is enlarged
   so corners are not cut off). Empty regions introduced by the rotation are
   marked in a `valid` mask and ignored.

Output: `04b_tilt_histogram.png`.

### B. Strong vertical edges (colour gradient)
`|g_x| > T` **and** `|g_x| > 2·|g_y|` (gradient horizontal ⇒ edge vertical).

**The gradient is computed on the colour image, not the gray image** (`color_sobel`):
the B, G and R channels are each smoothed and passed through Sobel separately; at
each pixel, the $(g_x, g_y)$ of the channel with the largest gradient magnitude is
kept. **Why?** Grayscale conversion collapses three channels into one number and
loses information: red (232, 26, 40) and green (60, 120, 20) spines both give
$Y \approx 90$, so there is no edge between them in the gray image. This bug was
found in the synthetic test (only 8 of 12 books were found on Windows); with the
fix, spine recall went 0.87 → 0.97 and top-1 0.79 → 0.87. Tilt estimation (A)
stays on the gray image, because it votes over all edges and a few missing edges
do not change the result.

### C. Long vertical lines
The vertical-edge map is averaged with a **vertical box filter** (1 column × L
rows) whose length is 6% of the image height: the result is the **density** of
vertical-edge pixels above/below each point. Places with density ≥ 0.55 are
“long lines”. *Linear filter + non-linear threshold.* (After the morphology
lecture we will compare this with an **opening** by a vertical line structuring
element.)

### R. Shelf rows (photos with several shelves)
**Problem:** v1 assumed a single shelf row in the photo. Most real photos show
2–5 shelves; then every “spine” ran from the very top to the very bottom, crossed
the shelf boards, and its OCR strip contained pieces of several different books
(e.g. the text of a book on the bottom shelf was highlighted where a book on the
upper shelf stands).

**Idea:** the wood texture and front edge of a shelf board are **horizontal**;
they contain no long vertical lines. In a row of books, on the other hand, every
spine boundary is a long vertical line. So the **row projection** of the long
lines from step C,
`rprof(y)` = fraction of row y's valid width covered by long vertical lines,
drops to ≈0 between shelves (the y-axis counterpart of step D).

1. `rprof` is smoothed with a 1-D Gaussian (`σ = 1%·h`).
2. **Hysteresis thresholding** (as in Canny): contiguous runs with
   `rprof ≥ 0.1·max` are candidates; those containing at least one point with
   `rprof ≥ 0.2·max` are shelf rows. The high threshold guarantees the run really
   contains books; the low threshold extends the row up to the tops of the tallest
   books (where there are few boundaries). Runs shorter than `6%·h` are dropped.
3. The cut between two neighbouring rows is the `rprof` minimum between them (the
   shelf board). Each row is padded by `L/2` (the box filter shortens lines at
   their ends) without crossing that cut.
4. If no run is found, the whole image is one row (v1 behaviour).

The following steps D–H are run **separately for each row**, so no spine can cross
a shelf board. Output: `07a_rows.png`.

**Trade-off:** preprocessing downscales the photo to 900 pixels in height; in a
photo with 3 shelves each shelf gets ~300 pixels and thin spines may become
indistinguishable. In the test, two synthetic shelves stacked on top of each
other give spine recall 0.71 with `work_height=900`, and 1.00 at the same
resolution per shelf (`1800`). For photos with many shelves `--work-height` can
be increased (at the cost of time).

### D. Column projection profile (per shelf row)
`profile(x)` = fraction of column x's valid height (within that shelf row) covered by long lines.
Smoothed with a 1-D Gaussian; **peaks = spine boundaries**.
Peak finding: local maximum + `peak_rel_height` threshold + at least
`min_spine_width` apart (greedy non-maximum suppression).
Output: `07b_profile.png`.

### E–F. Removing over-segmentation (dominant colour)
Problem: the baselines/cap lines of large letters also look like long vertical
edges and split a book in two. Solution: if two neighbouring pieces have the same
**dominant colour** and the boundary between them is weak, the boundary is removed.
Dominant colour = **histogram peak (mode)** of each channel, 32 bins.
**Why not the mean?** Text covers only a small part of a spine; the mode gives
the background colour, while the mean drifts towards the text colour.

### G. Vertical extent (top/bottom of the book)
Row projection of horizontal edges (within its own shelf row); the **first** row in
the upper half that covers ≥60% of the width = top of the book, the **last** row in
the lower half = bottom.
(The outermost row, not the strongest: strokes of large letters are strong too,
but they are inside the spine.)

### H. Rejecting empty regions
Regions with almost no edges inside (no text) are not counted as books
(empty space at the ends of the shelf).

### Final: back to original coordinates
`T = R · S` (scale, then rotate); corners are mapped back to the original image with `T⁻¹`.
Shelf rows are mapped the same way (thin white lines in `08_segmentation.png`).

**Relation to the literature:** Tsai et al. (2011) and Talker & Moses (2014) also
find spines from long line segments (Canny + Hough). In v2 we will replace steps
B–D with Canny + Hough and compare the two methods (the guideline item “compare
at least one alternative method”).

---

## 4. Geometric rectification (`pipeline/rectification.py`, `ip/geometry.py`) — W4

### 4.1 Inverse mapping
For each output pixel $(u,v)$ its source is computed: $(x,y)=T^{-1}(u,v)$.
Forward mapping causes holes and overlaps.

### 4.2 Bilinear interpolation
$f(x,y)\approx(1-a)(1-b)f_{00}+a(1-b)f_{01}+(1-a)b\,f_{10}+ab\,f_{11}$,
where $a,b$ are the fractional parts. Nearest neighbour is faster but jagged.

### 4.3 Rotation matrix
$$\begin{bmatrix}\alpha & \beta & (1-\alpha)c_x-\beta c_y\\ -\beta & \alpha & \beta c_x+(1-\alpha)c_y\end{bmatrix},\ \alpha=s\cos\theta,\ \beta=s\sin\theta$$
Because the y axis points down, a positive angle is counter-clockwise on screen.

### 4.4 Homography (projective transform)
4 point pairs → 2 equations each → 8×8 linear system $A\mathbf h=\mathbf b$.
The spine quadrilateral is mapped to an upright rectangle. In v1 the quads are
rotated rectangles, so this reduces to rotation+scaling; but the same code will
also correct perspective and leaning books in v2.

**Why directly from the original?** Every warp interpolates and blurs slightly.
Original → rectified is done in a single step, keeping full resolution.
The strip is scaled so that the spine width (the line height after rotation) is
at least 96 pixels (the range where Tesseract works well).

### 4.5 ±90° rotation
Spine text runs top-to-bottom (common for English books) or bottom-to-top (many
Turkish/European books). Both are tried.
`np.rot90` only permutes indices → **no interpolation error**.

---

## 5. Text enhancement (`pipeline/text_enhance.py`)

| Step | Operation | Why |
|---|---|---|
| a | 3×3 median | JPEG/salt-and-pepper noise, preserves edges |
| b | CLAHE | local contrast; one photo contains both dark and light spines |
| c | unsharp masking | sharpens letter edges |
| d | Otsu thresholding | automatic binary image |
| e | negative (if needed) | Tesseract expects dark text on a light background |
| f | white margin | helps Tesseract's page analysis |

### 5.1 Histogram equalization (W5–7)
$s_k=(L-1)\sum_{j=0}^{k}p_r(r_j)$ — the scaled cumulative distribution.
Test: the 3-bit example from the lecture slides (`n_k = 790, 1023, …` → `s_k = 1,3,5,6,6,7,7,7`)
is reproduced exactly (`test_equalization_textbook_example`).
OpenCV's formula subtracts `cdf_min`, so there can be a small difference at the dark end.

### 5.2 CLAHE (local, contrast-limited equalization)
1. The image is divided into tiles (2×8 on the rotated strip).
2. Each tile's histogram is clipped at `clip_limit · (tile pixel count / L)` and
   the excess is distributed equally over all bins → the slope of the CDF is
   limited, so noise in flat regions is not over-amplified.
3. So that tile borders do not show, each pixel is computed by **bilinear
   interpolation** of the mappings of the 4 nearest tile centres.

### 5.3 Otsu
The k that maximizes the between-class variance:
$$\sigma_B^2(k)=\frac{[m_G P_1(k)-m(k)]^2}{P_1(k)[1-P_1(k)]}$$
Everything is computed from the histogram: `O(MN + L)`.

### 5.4 Polarity (negative)
The background dominates the border of the strip. If most of the border is dark
in the binary image (light text / dark spine), $s = L-1-r$ is applied.

---

## 6. OCR (`pipeline/ocr.py`) — external component

Tesseract 5 (LSTM-based line recognizer). **We did not write the OCR**; our
contribution is what comes before it (finding, rectification, enhancement) and
after it (orientation selection, matching).
For each orientation, score = Σ (confidence/100 × number of alphanumeric characters in the word).
Upside-down text yields few, low-confidence words → this score works as an orientation classifier.
`--psm 6` = a single block of text. Language: `eng+tur`.

---

## 6b. Upright text: face-out books (`pipeline/upright_text.py`)

**Problem:** spine reading assumes the title is written **along** a narrow,
vertical spine (the strip is rotated ±90°). On a face-out book (cover visible)
the title is **horizontal**; spine reading cannot see it. Long vertical
structures in the cover picture (minarets, masts) can also split the cover into
false “spines”.

**Solution:** in addition to the spines, the whole deskewed photo is read
**without rotating it by 90°**.

1. **Single geometric transform** `T = R(θ)·S(s)`: first scaling (long side
   2000 px; small photos are enlarged at most 2.5×, since Tesseract prefers
   letters ~30 px tall), then rotation by the shelf tilt θ; inverse mapping +
   bilinear, a single warp. When shrinking, Gaussian first (anti-aliasing, same
   reason as §1.2). Border fill is white.
2. **OCR:** Tesseract `--psm 11` (“sparse text”: finds as much text as it can
   without assuming a layout). Two versions are read: gray and median + CLAHE
   (8×8 tiles). Tesseract's own global thresholding fails on different covers in
   the two versions, so the words are merged: if a box covers more than half of
   the kept boxes it is the same word, and the reading with the higher §6 score
   (confidence/100 × alphanumeric count) wins (“İSTAN” > “İST”; “BETTANY” vs
   “BETT”+“ANY”). The confidence threshold is higher than for spines (50): the
   whole photo produces many false words.
3. **Grouping (text regions):** psm 11 returns each line separately, but on a
   cover the title, subtitle and author are on different lines. Two words are
   **linked** if
   - the horizontal and vertical gap between their boxes is ≤ 1.5 × (mean height of the two words),
   - they are in the same **shelf row** (§3 R), and
   - there is no **spine/cover boundary** (the long vertical line of §3 D–F) between them.
   Text region = a **connected component** of this relation (union-find). The
   last two conditions keep a region on the book it is printed on: without them,
   random false words chained neighbouring covers and turned the whole shelf into
   one region (bookstore photo).
4. **Reading order:** a line = connected component of words that are
   “horizontally adjacent (gap ≤ 1.5 h) and overlap ≥ 30% vertically”; lines top
   to bottom, words left to right. Chaining neighbours also reads covers that lean
   by a few degrees correctly.
5. **Localization:** the region's box is mapped back to the original photo with
   `T⁻¹`; if it matches, this is what gets highlighted (the area where the title is
   printed, not the whole cover).

Output: `09_upright_text.png` (green: words, orange: regions `T0, T1, …`).
Time: ~2–4 s (two Tesseract calls). Can be turned off with `Config.upright_text=False`.

**Limitations:** decorative/handwritten cover fonts, low resolution and covers
seen in perspective get lost in OCR (in the bookstore photo “Son Ayı” and “Kayıp
Balina” are found, handwritten titles are not).

---

## 7. Matching (`pipeline/matching.py`)

**Levenshtein distance** (dynamic programming):
$D[i][j]=\min(D[i-1][j]+1,\ D[i][j-1]+1,\ D[i-1][j-1]+[a_i\ne b_j])$
Similarity $= 1 - d/\max(|a|,|b|)$.

Three scores; the result is the largest:
- **full:** similarity with the whole text (when the spine shows only the title)
- **partial:** best window of the text with the length of the title (title + author + publisher)
- **token:** best OCR word for each query word (word order / split words)

Normalization: lower case, fold Turkish characters to ASCII (ç→c, ı→i …),
remove everything that is not a letter or digit. Threshold `match_threshold = 0.55`;
below it the result is “not found”.

**Candidates:** spines (`#3`) and upright text regions (`T2`) are ranked in the same list.
**Ties:** a short query (“istanbul”) appears in many titles and all of them get
`partial = 1.0`; on a tie the candidate with the higher `full` score (similarity
of the whole text to the query) comes first. **Multiple matches:** every
candidate above the threshold is highlighted in the result image; the best in
green, the others in yellow (at most 8). `result.json` → the `matches` list holds
each candidate's kind, score and quadrilateral in the original photo.

---

## 8. Evaluation metrics (`evaluation.py`)

| Metric | Definition | Why |
|---|---|---|
| Precision / Recall | a detected spine is a TP if IoU ≥ 0.5 with an unmatched ground-truth spine | segmentation quality |
| IoU | polygons drawn as masks, then AND / OR | region overlap |
| Title CER | edit distance between the normalized title and the best window of the OCR text / title length | OCR quality |
| Top-1 / Top-3 | success if the true book is in the first k (spine candidate: the detection matched to that book; text-region candidate: its centre lies inside the book's polygon) | the actual goal of the application |
| Time | seconds per stage | “processing time” in the guideline |

**Note:** MSE/PSNR/SSIM are not primary metrics for this problem (we have no
“clean” reference image); in synthetic experiments they can be used as an
additional analysis of the enhancement step.

---

## 9. Likely questions from the instructor (self-test)

1. What is the difference between correlation and convolution? Which one does the code use, and why does it not matter?
2. Why did you apply a Gaussian before downscaling? How was σ chosen?
3. Why did you fold the orientation angles modulo 180° in the tilt histogram?
4. What is the difference between gx and gy in Sobel, and why does a vertical edge mean a large |gx|?
5. Why does box filter + threshold select long lines? Why is the box filter alone not enough? (Hint: the column mean of a linear filter's output equals the column mean of the original.)
6. Why the histogram mode, rather than the mean, for the dominant colour?
7. Why is inverse mapping better than forward mapping?
8. Write the bilinear interpolation formula. Why do the weights of the 4 neighbours sum to 1?
9. Why does a homography need 4 points?
10. What does the “clip limit” do in CLAHE? What is its advantage over global equalization?
11. Explain Otsu's formula; why can it be computed from the histogram?
12. Why do you give Tesseract a binary image? When is the gray image better?
13. What is the complexity of Levenshtein? Why is the “partial” score needed?
14. Why is there a speed difference between scratch and OpenCV? (C++, SIMD, fixed-point arithmetic)
15. Why do you look for edges in the colour image rather than the gray image? What information is lost in grayscale conversion? Give an example.
16. How do you find the shelf rows? Why does the row projection drop to zero on a shelf board? Why hysteresis rather than a single threshold?
17. Why can spine reading not see the title of a face-out book? With which transform do you read upright text, and how do you group the words?
18. Why do the shelf-row and spine-boundary conditions exist in word grouping? What would happen without them?
