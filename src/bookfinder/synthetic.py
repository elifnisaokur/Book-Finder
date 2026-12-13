"""Synthetic bookshelf images with exact ground truth.

PURPOSE: development, unit tests and *controlled* experiments where one factor
(tilt, noise, blur, illumination) is varied at a time. Synthetic images do NOT
replace the real photo dataset in the report; they complement it.

Degradations follow models from the lectures:
  illumination   f(x,y) = i(x,y) r(x,y)   (image formation model, W3): the clean
                 rendering is the reflectance r, multiplied by a smooth
                 illumination field i (linear gradient + dark vignette)
  exposure       gamma curve s = r^gamma (W5-6)
  blur           Gaussian low-pass
  noise          additive Gaussian noise
  tilt           rotation about the image centre (camera roll)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TITLES = [
    ("Pride and Prejudice", "Jane Austen"), ("Moby Dick", "Herman Melville"),
    ("Crime and Punishment", "Dostoevsky"), ("War and Peace", "Leo Tolstoy"),
    ("The Odyssey", "Homer"), ("Dracula", "Bram Stoker"),
    ("Frankenstein", "Mary Shelley"), ("Great Expectations", "Charles Dickens"),
    ("Jane Eyre", "Charlotte Bronte"), ("The Republic", "Plato"),
    ("Ince Memed", "Yasar Kemal"), ("Calikusu", "Resat Nuri"),
    ("Sinekli Bakkal", "Halide Edib"), ("Kuyucakli Yusuf", "Sabahattin Ali"),
    ("Digital Image Processing", "Gonzalez Woods"), ("Computer Vision", "Szeliski"),
    ("Don Quixote", "Cervantes"), ("Anna Karenina", "Leo Tolstoy"),
    ("The Iliad", "Homer"), ("Ulysses", "James Joyce"),
    ("Madame Bovary", "Flaubert"), ("Les Miserables", "Victor Hugo"),
]

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf", "/Library/Fonts/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
]


def _fonts() -> list[str]:
    found = [f for f in FONT_CANDIDATES if Path(f).exists()]
    if not found:
        raise RuntimeError("no TrueType font found; edit FONT_CANDIDATES in synthetic.py")
    return found


@dataclass
class Degradation:
    tilt_deg: float = 0.0
    noise_sigma: float = 0.0
    blur_sigma: float = 0.0
    illum_strength: float = 0.0      # 0 = uniform, 0.6 = strong gradient
    gamma: float = 1.0


def _fit_font(draw, text, font_path, max_w, max_h):
    size = int(max_h)
    while size > 8:
        font = ImageFont.truetype(font_path, size)
        l, t, r, b = draw.textbbox((0, 0), text, font=font)
        if r - l <= max_w and b - t <= max_h:
            return font, (l, t, r, b)
        size -= 2
    font = ImageFont.truetype(font_path, 8)
    return font, draw.textbbox((0, 0), text, font=font)


def render_shelf(rng: np.random.Generator, n_books: int = 12, height: int = 900,
                 width: int = 1300) -> tuple[np.ndarray, list[dict]]:
    """Clean rendering (the reflectance r(x,y)) + ground-truth polygons."""
    fonts = _fonts()
    canvas = Image.new("RGB", (width, height), (60, 38, 22))          # dark wood
    draw = ImageDraw.Draw(canvas)
    picks = rng.choice(len(TITLES), size=min(n_books, len(TITLES)), replace=False)
    widths = rng.integers(55, 115, size=len(picks)).astype(float)
    widths *= min(1.0, (width - 40) / widths.sum())
    x = (width - widths.sum()) / 2
    books = []
    for idx, w in zip(picks, widths):
        title, author = TITLES[idx]
        w = int(w)
        h = int(height * rng.uniform(0.72, 0.92))
        y1, y0 = height - 30, height - 30 - h
        base = rng.integers(20, 235, 3)
        dark_bg = base.mean() < 128
        fg = (240, 235, 220) if dark_bg else (20, 20, 25)
        draw.rectangle([x, y0, x + w - 1, y1], fill=tuple(int(c) for c in base))

        # text is rendered horizontally, then rotated onto the spine
        txt = title if rng.random() < 0.5 else f"{title}  {author}"
        tmp = Image.new("RGBA", (h, w), (0, 0, 0, 0))
        tdraw = ImageDraw.Draw(tmp)
        font, (l, t, r, b) = _fit_font(tdraw, txt, fonts[rng.integers(len(fonts))], 0.85 * h, 0.55 * w)
        tdraw.text(((h - (r - l)) / 2 - l, (w - (b - t)) / 2 - t), txt, font=font, fill=fg + (255,))
        direction = "top_to_bottom" if rng.random() < 0.5 else "bottom_to_top"
        tmp = tmp.rotate(-90 if direction == "top_to_bottom" else 90, expand=True)
        canvas.paste(tmp, (int(x), y0), tmp)

        books.append({"title": title, "author": author, "text": txt, "direction": direction,
                      "polygon": [[x, y0], [x + w - 1, y0], [x + w - 1, y1], [x, y1]]})
        x += w
    return np.array(canvas)[..., ::-1].copy(), books   # RGB -> BGR


def degrade(img: np.ndarray, books: list[dict], d: Degradation,
            rng: np.random.Generator) -> tuple[np.ndarray, list[dict]]:
    H, W = img.shape[:2]
    f = img.astype(np.float64) / 255.0
    if d.illum_strength > 0:
        yy, xx = np.mgrid[0:H, 0:W] / max(H, W)
        ang = rng.uniform(0, 2 * np.pi)
        ramp = np.cos(ang) * xx + np.sin(ang) * yy
        ramp = (ramp - ramp.min()) / (np.ptp(ramp) + 1e-9)
        r2 = ((xx - 0.5 * W / max(H, W)) ** 2 + (yy - 0.5 * H / max(H, W)) ** 2)
        i_field = (1 - d.illum_strength * ramp) * (1 - 0.5 * d.illum_strength * r2 / r2.max())
        f *= i_field[..., None]                                       # f = i * r
    if d.gamma != 1.0:
        f = np.power(np.clip(f, 0, 1), d.gamma)
    out = np.clip(f * 255, 0, 255).astype(np.uint8)

    if d.tilt_deg:
        # fill uncovered corners with the shelf color (a mirrored border would
        # create fake books that never occur in a real photo)
        M = cv2.getRotationMatrix2D(((W - 1) / 2, (H - 1) / 2), d.tilt_deg, 1.0)
        fill = tuple(int(c) for c in np.median(out[:20].reshape(-1, 3), axis=0))
        out = cv2.warpAffine(out, M, (W, H), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
        for b in books:
            p = np.hstack([np.array(b["polygon"]), np.ones((4, 1))]) @ M.T
            b["polygon"] = p.tolist()
    if d.blur_sigma > 0:
        out = cv2.GaussianBlur(out, (0, 0), d.blur_sigma)
    if d.noise_sigma > 0:
        out = np.clip(out + rng.normal(0, d.noise_sigma, out.shape), 0, 255).astype(np.uint8)
    return out, books


def make_sample(seed: int, d: Degradation, n_books: int = 12) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    img, books = render_shelf(rng, n_books)
    img, books = degrade(img, books, d, rng)
    ann = {"synthetic": True, "seed": seed, "degradation": d.__dict__, "books": books}
    return img, ann


def write_sample(out_dir: Path, name: str, img: np.ndarray, ann: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    ann = dict(ann, image=f"{name}.jpg")
    (out_dir / f"{name}.json").write_text(json.dumps(ann, indent=2), encoding="utf-8")
