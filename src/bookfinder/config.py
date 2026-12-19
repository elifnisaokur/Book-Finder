"""All tunable parameters of the pipeline in one place.

Every parameter here is referenced in docs/ALGORITHMS.md, which explains *why*
each value was chosen. Change values from the
command line (see scripts/find_book.py) instead of editing code when running
experiments, so that every experiment is reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, field


@dataclass
class Config:
    # --- implementation backend -------------------------------------------
    # "scratch": our own NumPy implementations (bookfinder.ip)
    # "opencv" : the same operations through OpenCV (reference / speed baseline)
    backend: str = "scratch"

    # --- 1. preprocessing --------------------------------------------------
    work_height: int = 900          # analysis resolution (px); originals are kept for OCR
    denoise: str = "gaussian"       # "gaussian" | "median" | "none"
    gaussian_ksize: int = 5
    gaussian_sigma: float = 1.0
    median_ksize: int = 3

    # --- 2. spine detection ------------------------------------------------
    max_tilt_deg: float = 25.0      # search range of the global deskew angle
    tilt_bin_deg: float = 0.5       # resolution of the orientation histogram
    edge_percentile: float = 85.0   # gradient magnitudes above this percentile are "edges"
    verticality_ratio: float = 2.0  # |gx| must be this many times larger than |gy|
    line_len_frac: float = 0.06     # length of the vertical box filter (fraction of height)
    line_density: float = 0.55      # min. local density of vertical edges for a "long line"
    # shelf rows (photos showing several shelves)
    row_thr: float = 0.2            # a shelf row needs long-line coverage >= row_thr * max of the row profile ...
    row_thr_lo: float = 0.1         # ... and extends while the coverage is >= row_thr_lo * max (hysteresis)
    row_sigma_frac: float = 0.01    # 1-D Gaussian smoothing of the row profile (fraction of height)
    min_row_frac: float = 0.06      # rows lower than this fraction of the height are ignored
    profile_sigma: float = 2.0      # 1-D Gaussian smoothing of the column profile
    peak_rel_height: float = 0.18   # a boundary peak must reach this fraction of the max
    min_spine_frac: float = 0.012   # min spine width (fraction of image width)
    max_spine_frac: float = 0.30    # max spine width (fraction of image width)
    # refinement of the raw segments
    color_bins: int = 32            # histogram bins per channel for the dominant color
    merge_color_tol: int = 1        # neighbours whose dominant colors differ <= this many bins ...
    merge_max_strength: float = 0.5 # ... and whose boundary is weaker than this (rel. to max) merge
    min_edge_density: float = 0.02  # segments with fewer edge pixels (no text) are dropped
    extent_min_frac: float = 0.6    # top/bottom edge must cover this fraction of the spine width

    # --- 3. rectification -------------------------------------------------
    min_text_height_px: int = 96    # rectified strip is scaled so the spine width >= this

    # --- 4. text enhancement ----------------------------------------------
    enhancement: str = "clahe"      # "clahe" | "equalize" | "stretch" | "none"
    clahe_tiles: tuple = (2, 8)     # (rows, cols) of tiles on the rotated strip
    clahe_clip: float = 2.0
    unsharp_sigma: float = 1.5
    unsharp_amount: float = 1.0     # k in g = f + k (f - blur(f)); k > 1 is high-boost
    binarize: bool = True           # Otsu threshold before OCR

    # --- 5. OCR -------------------------------------------------------------
    ocr_lang: str = "eng+tur"
    ocr_psm: int = 6                # Tesseract page segmentation mode (6 = single block)
    ocr_workers: int = 0            # spines read in parallel (0 = number of CPU cores, 1 = one by one)
    min_word_conf: float = 30.0

    # --- 5b. horizontal text (face-out covers, labels) ---------------------
    upright_text: bool = True       # also OCR the upright (deskewed) photo, not only the spines
    upright_max_px: int = 2000      # that image is scaled so its longer side is this many px
    upright_max_upscale: float = 2.5
    upright_psm: int = 11           # Tesseract "sparse text": as much text as possible, any layout
    upright_min_conf: float = 50.0  # stricter than on spines: the whole photo yields many false words
    upright_clahe_tiles: tuple = (8, 8)
    group_gap: float = 1.5          # words closer than group_gap * (mean word height) -> same text region

    # --- 6. matching ------------------------------------------------------
    match_threshold: float = 0.55   # below this score we report "not found"

    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
