"""Streamlit interface: shows the book-finder pipeline step by step.

Run (from the project root):
    python -m streamlit run app.py

It does not modify the pipeline: BookFinder.find(..., out_dir=...) is run and the
intermediate outputs it writes to disk (result.png, 01_gray ... 09_upright_text, spines/)
are shown in tabs. Each run is saved under outputs/app/<timestamp>/.
"""

from __future__ import annotations

import io
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

if __name__ == "__main__" and not st.runtime.exists():
    # `python app.py` (e.g. the ▷ button in VS Code) -> relaunch itself with `streamlit run app.py`
    from streamlit.web import cli as stcli

    sys.argv = ["streamlit", "run", str(Path(__file__).resolve())]
    sys.exit(stcli.main())

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pytesseract  # noqa: E402

from bookfinder.config import Config  # noqa: E402
from bookfinder.finder import BookFinder  # noqa: E402

OUT_ROOT = ROOT / "outputs" / "app"

STAGE_LABELS = {
    "preprocess": "1. Preprocessing",
    "detection": "2. Shelf rows and spine detection",
    "rectification": "3. Geometric rectification",
    "enhancement": "4. Text enhancement",
    "ocr": "5. Spine OCR (Tesseract)",
    "upright_ocr": "6. Upright text OCR (covers)",
    "matching": "7. Matching",
}

KIND_NAMES = {"spine": "spine", "text": "text region"}

CONTRAST_NAMES = {
    "clahe": "CLAHE",
    "equalize": "global histogram equalization",
    "stretch": "contrast stretching",
    "none": "no contrast step",
}


# ----------------------------------------------------------------------------
# Step descriptions (summarized from docs/ALGORITHMS.md)
# ----------------------------------------------------------------------------
def descriptions(cfg: Config) -> dict[str, str]:
    k, s = cfg.gaussian_ksize, cfg.gaussian_sigma
    return {
        "pre": (
            "The colour photo is converted to gray with the BT.601 weights "
            "($Y = 0.299R + 0.587G + 0.114B$) and downscaled to at most "
            f"{cfg.work_height} pixels in height; a Gaussian filter applied before downscaling "
            f"prevents aliasing. Noise is then reduced with a {k}×{k} Gaussian ($\\sigma = {s}$); "
            "the full-resolution gray image is kept for OCR."
        ),
        "tilt": (
            "Sobel gradient directions are folded into $[-90°, 90°)$ and a magnitude-weighted "
            "orientation histogram is built from the strong pixels (magnitude above the "
            f"{cfg.edge_percentile:.0f}th percentile); the peak of the smoothed histogram is the "
            "shelf tilt. The image is rotated by this angle so that the spines become vertical."
        ),
        "rows": (
            "Strong vertical edges ($|g_x| > "
            f"{cfg.verticality_ratio:g}\\,|g_y|$) are taken from the colour Sobel gradient; a "
            "vertical box filter + threshold keeps only the long vertical lines. A shelf board has "
            "no long vertical lines, so the **row projection** of these lines drops to zero "
            "between shelves. Hysteresis thresholding (high threshold "
            f"{cfg.row_thr:g}, low threshold {cfg.row_thr_lo:g} × maximum) finds the shelf rows, "
            "and the following steps run separately for each row, so no spine can cross a shelf."
        ),
        "profile": (
            "In each shelf row, the fraction of every column covered by long lines (the column "
            "profile) is smoothed with a 1-D Gaussian and its peaks are taken as spine boundaries. "
            "Each subplot in the figure is the profile of one shelf row."
        ),
        "seg": (
            "Neighbouring pieces with the same dominant colour (mode of the channel histograms) "
            "and a weak boundary between them are merged, and empty regions without text are "
            "dropped. The top and bottom of each spine are found within its own shelf row from the "
            "row projection of horizontal edges. The quadrilaterals are mapped back to the "
            "original photo coordinates with $T^{-1}$ (thin white lines: shelf rows)."
        ),
        "text": (
            "The cover titles of face-out books are horizontal, so spine reading (±90° rotation) "
            "cannot see them. The whole deskewed photo is therefore also read with Tesseract's "
            "sparse-text mode (--psm 11), and the words are grouped into text regions (T0, T1, …): "
            "words that are close together, in the same shelf row and with no spine boundary "
            "between them form one region. The box of the matching region is highlighted in the "
            "result image."
        ),
        "spine": (
            "Each spine is rectified into an upright strip directly from the full-resolution "
            "original with a homography and bilinear interpolation (inverse mapping). The strip "
            "then goes through a 3×3 median, "
            f"{CONTRAST_NAMES.get(cfg.enhancement, cfg.enhancement)}, unsharp masking and Otsu "
            "thresholding; if the background is dark the negative is taken, because Tesseract "
            "expects dark text on a light background."
        ),
        "ocr": (
            "The OCR text of the spines (the more confident of the two reading directions) and of "
            "the upright text regions is compared with the query using three kinds of Levenshtein "
            "similarity (full, partial, token); the score is the largest of them. Every candidate "
            f"above the {cfg.match_threshold:.2f} threshold is highlighted (best in green, others in "
            "yellow); on a tie, the candidate whose whole text is closer to the query (full) comes "
            "first."
        ),
    }


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def locate_tesseract() -> bool:
    """If Tesseract is not on PATH, look in the default Windows install folders."""
    if shutil.which(pytesseract.pytesseract.tesseract_cmd):
        return True
    candidates = [Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
                  Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe")]
    if os.environ.get("LOCALAPPDATA"):
        candidates.append(Path(os.environ["LOCALAPPDATA"]) / "Programs" / "Tesseract-OCR" / "tesseract.exe")
    for p in candidates:
        if p.exists():
            pytesseract.pytesseract.tesseract_cmd = str(p)
            return True
    return False


def load_photo(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Read the uploaded file (EXIF orientation applied, like cv2.imread). Returns (RGB, BGR)."""
    rgb = np.asarray(ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB"))
    return rgb, np.ascontiguousarray(rgb[:, :, ::-1])


def run_search(data: bytes, title: str, cfg: Config) -> dict:
    rgb, bgr = load_photo(data)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out_dir = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S_"), dir=OUT_ROOT))
    t0 = time.perf_counter()
    res = BookFinder(cfg).find(bgr, title, out_dir=out_dir)
    wall = time.perf_counter() - t0
    res.pop("image", None)          # the same image was saved as out_dir/result.png
    return {"res": res, "out": out_dir, "original": rgb, "cfg": cfg, "wall": wall}


def fit_images(max_vh: int) -> None:
    """Make every image follow the window: column width, but at most max_vh % of the window height.

    st.image(width="stretch") only follows the column width, so a portrait shelf photo stays
    taller than the screen however small the window gets. object-fit keeps the aspect ratio;
    in fullscreen mode Streamlit's own inline max-height still takes precedence. An image that
    ends up narrower than its column is centred in it.
    """
    st.html(f"""<style>
    [data-testid="stImageContainer"] img {{
        width: 100% !important;
        height: auto;
        max-height: {max_vh}vh;
        object-fit: contain;
    }}
    [data-testid="stImageCaption"] {{ width: 100% !important; }}
    [data-testid="stFullScreenFrame"] > div:has(> [data-testid="stImage"]) {{ margin: 0 auto; }}
    </style>""")


def show(path: Path, caption: str | None = None) -> None:
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.warning(f"`{path.name}` not found.")


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Book Finder", page_icon="📚", layout="wide")
st.title("📚 Book Finder")
st.caption("CENG471 – Image Processing term project: finding a book in a shelf photo with "
           "spine detection, enhancement and OCR")

with st.sidebar:
    st.header("Settings")
    backend = st.radio("Implementation", ["scratch", "opencv"],
                       format_func={"scratch": "From scratch (NumPy)", "opencv": "OpenCV"}.get,
                       help="The same operations: our own NumPy implementations or OpenCV (speed comparison).")
    enhancement = st.selectbox("Contrast enhancement", list(CONTRAST_NAMES),
                               format_func=CONTRAST_NAMES.get)
    binarize = st.checkbox("Binarize with Otsu before OCR", value=True)
    upright = st.checkbox("Also search face-out books (upright text OCR)", value=True,
                          help="Cover titles are read from the whole photo without rotating it (+2–4 s).")
    st.caption("Settings take effect on the next **Search**.")

    st.header("Display")
    img_vh = st.slider("Image height (% of window height)", min_value=20, max_value=100, value=70, step=5,
                       help="Images shrink to fit the column width and this share of the browser "
                            "window's height, and follow the window when it is resized.")

fit_images(img_vh)

with st.form("search"):
    c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
    upload = c1.file_uploader("Shelf photo", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"])
    title = c2.text_input("Book title", placeholder="e.g. İnce Memed")
    submitted = c2.form_submit_button("Search", type="primary", width="stretch")

if submitted:
    if upload is None:
        st.error("Please upload a shelf photo.")
    elif not title.strip():
        st.error("Please enter the title of the book to search for.")
    elif not locate_tesseract():
        st.error("Tesseract was not found. Install it from https://github.com/UB-Mannheim/tesseract/wiki "
                 "(tick the Turkish language) and add the install folder to PATH.")
    else:
        cfg = Config(backend=backend, enhancement=enhancement, binarize=binarize, upright_text=upright)
        with st.spinner("Processing the photo: shelf rows, spine detection, enhancement and OCR…"):
            try:
                st.session_state["run"] = run_search(upload.getvalue(), title.strip(), cfg)
            except pytesseract.TesseractError as e:
                st.error(f"Tesseract error: {e}. Make sure the `eng` and `tur` language packs are installed.")
            except Exception as e:  # noqa: BLE001 - show it in the UI instead of crashing the app
                st.exception(e)

run = st.session_state.get("run")
if run is None:
    st.info("Upload a shelf photo, enter a book title, then press **Search**.")
    st.stop()

res, out, cfg = run["res"], run["out"], run["cfg"]
ranking = res["ranking"]
best = res.get("best")
matches = res.get("matches", [])
desc = descriptions(cfg)


def cand_name(c: dict) -> str:
    return f"spine {c['label']}" if c["kind"] == "spine" else f"text region {c['label']} (cover)"


# --- result -------------------------------------------------------------------
if not ranking:
    st.warning(f"Could not search for “{res['query']}”: no readable spine or text was found in the photo.")
elif best:
    st.success(f"Found “{res['query']}”: {cand_name(best)}, score {best['score']:.2f}")
    if len(matches) > 1:
        others = ", ".join(f"{cand_name(c)} ({c['score']:.2f})" for c in matches[1:])
        st.info(f"Other candidates above the threshold (yellow in the result): {others}")
else:
    st.warning(f"“{res['query']}” not found: best score {ranking[0]['score']:.2f}, "
               f"threshold {cfg.match_threshold:.2f}.")

c1, c2 = st.columns(2)
with c1:
    st.image(run["original"], caption="Uploaded photo", width="stretch")
with c2:
    show(out / "result.png", "Result (result.png): best match in green, other matches in yellow")

# --- summary and timings --------------------------------------------------------
timings = {k: v for k, v in res["timings_s"].items() if k != "total"}
stage_total = sum(timings.values())

m = st.columns(6)
m[0].metric("Shelf tilt", f"{res['tilt_deg']:.1f}°")
m[1].metric("Shelf rows", res.get("num_rows", 1))
m[2].metric("Spines found", res["num_spines"])
m[3].metric("Text regions", res.get("num_text_regions", 0))
m[4].metric("Best score", f"{ranking[0]['score']:.2f}" if ranking else "–")
m[5].metric("Total time", f"{stage_total:.2f} s")

st.subheader("Stage timings")
st.dataframe(
    [{"Stage": STAGE_LABELS.get(k, k), "Time (s)": v, "Share": 100 * v / stage_total if stage_total else 0}
     for k, v in timings.items()],
    column_config={
        "Time (s)": st.column_config.NumberColumn(format="%.3f"),
        "Share": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100),
    },
    hide_index=True,
)
st.caption(f"Implementation: **{cfg.backend}** · Sum of the stages {stage_total:.2f} s · "
           f"{run['wall']:.2f} s including writing the intermediate outputs to disk · Outputs: `{out}`")

# --- step by step -----------------------------------------------------------------
tabs = st.tabs(["1 · Preprocessing", "2 · Tilt histogram", "3 · Shelf rows", "4 · Column profile",
                "5 · Spine segmentation", "6 · Spine enhancement", "7 · Upright text (covers)",
                "8 · OCR ranking"])

with tabs[0]:
    st.markdown(desc["pre"])
    cols = st.columns(3)
    for col, (name, cap) in zip(cols, [("01_gray", "Grayscale (full resolution)"),
                                       ("02_resized", "Downscaled (Gaussian + sampling)"),
                                       ("03_denoised", "Denoised")]):
        with col:
            show(out / f"{name}.png", cap)

with tabs[1]:
    st.markdown(desc["tilt"])
    st.markdown(f"Estimated tilt: **{res['tilt_deg']:.1f}°**")
    c1, c2 = st.columns(2)
    with c1:
        show(out / "04b_tilt_histogram.png", "Magnitude-weighted gradient orientation histogram")
    with c2:
        show(out / "04_deskewed.png", "Deskewed image")

with tabs[2]:
    st.markdown(desc["rows"])
    cols = st.columns(3)
    for col, (name, cap) in zip(cols, [("05_gradient_mag", "Gradient magnitude"),
                                       ("06_vertical_edges", "Strong vertical edges"),
                                       ("07_long_lines", "Long vertical lines")]):
        with col:
            show(out / f"{name}.png", cap)
    show(out / "07a_rows.png", f"Row profile of the long lines and the {res.get('num_rows', 1)} shelf rows found")

with tabs[3]:
    st.markdown(desc["profile"])
    show(out / "07b_profile.png", "Column profile of each shelf row and the spine boundaries found (green)")

with tabs[4]:
    st.markdown(desc["seg"])
    show(out / "08_segmentation.png", f"{res['num_spines']} spines found")

with tabs[5]:
    st.markdown(desc["spine"])
    st.caption("Rows in each image, top to bottom: **input** (rectified strip) → **median** → "
               "**contrast** → **sharpened** → **binary**. `cw`/`ccw` in the title is the chosen reading "
               "direction (top-to-bottom / bottom-to-top), `ocr_binary`/`ocr_gray` the image given to OCR.")
    montages = sorted((out / "spines").glob("spine_*.png"))
    if not montages:
        st.info("No spines to show.")
    scores = {r["index"]: r["score"] for r in ranking if r["kind"] == "spine"}
    matched = {c["index"] for c in matches if c["kind"] == "spine"}
    cols = st.columns(2)
    for i, path in enumerate(montages):
        idx = int(path.stem.split("_")[1])
        cap = f"Spine #{idx} · score {scores.get(idx, 0):.2f}"
        if best and best["kind"] == "spine" and idx == best["index"]:
            cap += " · ✅ best match"
        elif idx in matched:
            cap += " · match"
        with cols[i % 2]:
            show(path, cap)

with tabs[6]:
    st.markdown(desc["text"])
    if cfg.upright_text:
        show(out / "09_upright_text.png", "Deskewed photo: OCR words (green) and text regions (orange)")
    else:
        st.info("Upright text reading is turned off.")

with tabs[7]:
    st.markdown(desc["ocr"])
    if ranking:
        best_key = (best["kind"], best["index"]) if best else None
        matched = {(c["kind"], c["index"]) for c in matches}
        st.dataframe(
            [{"Candidate": r["label"], "Kind": KIND_NAMES.get(r["kind"], r["kind"]),
              "Result": "✅ best" if (r["kind"], r["index"]) == best_key
              else ("match" if (r["kind"], r["index"]) in matched else ""),
              "Score": r["score"], "full": r["full"], "partial": r["partial"],
              "token": r["token"], "OCR text": r["text"]} for r in ranking],
            column_config={
                "Score": st.column_config.ProgressColumn(format="%.2f", min_value=0.0, max_value=1.0),
                "full": st.column_config.NumberColumn(format="%.2f"),
                "partial": st.column_config.NumberColumn(format="%.2f"),
                "token": st.column_config.NumberColumn(format="%.2f"),
                "OCR text": st.column_config.TextColumn(width="large"),
            },
            hide_index=True,
            width="stretch",
        )
    else:
        st.info("No candidates to rank.")
