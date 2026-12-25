"""Draws the report figures from the bookshop photograph (project code unchanged).

Place in the repository root and run:
    python report_figures.py --out outputs/report_figures
Run real_photo_check.py first for the figure with blurred, noisy and dark versions.
"""
import argparse, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from bookfinder.config import Config
from bookfinder.finder import BookFinder

plt.rcParams.update({"font.size": 9, "font.family": "sans-serif"})
rgb = lambda im: im if im.ndim == 2 else im[..., ::-1]


def panels(path, imgs, titles, width=6.6, dpi=200):
    r = [im.shape[1] / im.shape[0] for im in imgs]
    fig, ax = plt.subplots(1, len(imgs), figsize=(width, width / sum(r) + 0.3), gridspec_kw={"width_ratios": r})
    for a, im, t in zip(np.atleast_1d(ax), imgs, titles):
        a.imshow(rgb(im), cmap="gray"); a.set_title(t, fontsize=9); a.axis("off")
    fig.tight_layout(pad=0.4); fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.03); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image"); ap.add_argument("--check", default="outputs/real_check")
    ap.add_argument("--out", default="outputs/report_figures")
    a = ap.parse_args()
    p = Path(a.image) if a.image else ROOT / "data/real/2.jpeg"
    img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    bf = BookFinder(Config())
    runs = {q: bf.find(img, t, out_dir=out / q) for q, t in {
        "cover": "Istanbul Uc Sehrin Hikayesi", "spine": "Bizans Devrinde Bogazici", "wrong": "Eski Istanbul"}.items()}
    d = out / "cover"
    rd = lambda n: cv2.imread(str(d / n))
    an = bf.analyze(img); det = an.detection
    desk = det.stages["04_deskewed"]

    panels(out / "cover_strip.jpg", [img, rd("08_segmentation.png"), runs["cover"]["image"]],
           ["1. Shelf photo", "2. Detected regions", "3. Search result"])

    # Gaussian steps of preprocess.py on one part of the photo
    g = an.prep.gray_full; H, W = g.shape; small, work = an.prep.stages["02_resized"], an.prep.work
    plain = bf.ops.resize(g, small.shape[1], small.shape[0])   # reduced without the first Gaussian
    x0, y0, w, h = 135, 772, 110, 96
    boxed = img.copy(); k = H / small.shape[0]
    cv2.rectangle(boxed, (int(x0 * k), int(y0 * k)), (int((x0 + w) * k), int((y0 + h) * k)), (0, 0, 255), 12)
    cut = [np.clip(z[y0:y0 + h, x0:x0 + w], 0, 255) for z in (plain, small, work)]
    fig, ax = plt.subplots(1, 4, figsize=(6.6, 2.35), gridspec_kw={"width_ratios": [0.563 * 1.15, 1.146, 1.146, 1.146]})
    ax[0].imshow(rgb(boxed)); ax[0].set_title("Original photo", fontsize=8)
    for z, c, t in zip(ax[1:], cut, ["Reduced without blur", "Gaussian, then reduced", "After the 5 × 5 Gaussian"]):
        z.imshow(c, cmap="gray", vmin=0, vmax=230, interpolation="nearest"); z.set_title(t, fontsize=8)
    for z in ax: z.axis("off")
    fig.tight_layout(pad=0.4); fig.savefig(out / "gauss.png", dpi=250, bbox_inches="tight", pad_inches=0.03); plt.close(fig)

    panels(out / "edges.png", [rd("05_gradient_mag.png"), rd("06_vertical_edges.png"), rd("07_long_lines.png")],
           ["Gradient magnitude", "Vertical edges", "Long lines"])

    prof = det.plots["profile"]
    fig = plt.figure(figsize=(6.6, 4.1)); gs = fig.add_gridspec(len(prof), 2, width_ratios=[1, 1.35])
    a0 = fig.add_subplot(gs[:, 0]); a0.imshow(desk, cmap="gray"); a0.axis("off")
    for i, q in enumerate(prof):
        y0, y1 = q["y0"], q["y1"]
        a0.plot([0, desk.shape[1] - 1, desk.shape[1] - 1, 0, 0], [y0, y0, y1, y1, y0], color="#FFC933", lw=1, ls="--")
        for x in q["merged_bounds"]:
            a0.plot([x, x], [y0, y1], color="#33DD33", lw=1.2)
        a0.text(6, y0 + 8, f"row {i}", color="#FFC933", va="top", fontsize=8)
        ax = fig.add_subplot(gs[i, 1])
        ax.plot(q["raw"], color="#BBBBBB", lw=0.8); ax.plot(q["smooth"], color="#116B68", lw=1.2)
        ax.plot(q["peaks"], q["smooth"][q["peaks"]], "o", color="#1FA31F", ms=3.5)
        ax.set_ylabel(f"row {i}"); ax.set_xlim(0, desk.shape[1])
        if i < len(prof) - 1: ax.set_xticklabels([])
        else: ax.set_xlabel("column x (pixels)")
    fig.tight_layout(pad=0.5); fig.savefig(out / "profiles.png", dpi=200, bbox_inches="tight", pad_inches=0.03); plt.close(fig)

    names = [("a_input", "Input"), ("b_median", "Median"), ("c_contrast", "CLAHE"), ("d_sharpened", "Unsharp"), ("e_binary", "Otsu")]
    for idx in (9, 10):
        s = an.spines[idx]; st = s.enhanced[s.ocr.orientation]
        h, w = st["a_input"].shape[:2]
        fig, ax = plt.subplots(5, 1, figsize=(6.2, 5 * (5.4 * h / w + 0.08)))
        for a_, (k, n) in zip(ax, names):
            a_.imshow(st[k], cmap="gray", vmin=0, vmax=255); a_.set_xticks([]); a_.set_yticks([])
            a_.set_ylabel(n, rotation=0, ha="right", va="center")
        fig.tight_layout(pad=0.3, h_pad=0.25); fig.savefig(out / f"spine_{idx:02d}.png", dpi=200, bbox_inches="tight", pad_inches=0.03); plt.close(fig)
        print(idx, s.ocr.text, s.ocr.variant, st["a_input"].shape)

    panels(out / "regions.png", [rd("08_segmentation.png"), rd("09_upright_text.png")],
           ["Spine candidates", "Upright words and text regions"], width=4.8)
    panels(out / "results.png", [runs[k]["image"] for k in runs],
           ["(a) Correct cover", "(b) Correct spine", "(c) Wrong first choice"])

    c = Path(a.check)
    if c.exists():
        import json
        rep = json.loads((c / "real_check.json").read_text(encoding="utf-8"))
        ks = [("original", "Original"), ("dark", "Dark"), ("noise_30", "Noise σ = 30"), ("blur_3", "Blur σ = 3")]
        panels(out / "degraded.jpg", [cv2.imread(str(c / f"{k}_segmentation.png")) for k, _ in ks],
               [f"{n}\n{rep[k]['summary']['correct_shown']} of 11 found" for k, n in ks])


if __name__ == "__main__":
    main()
