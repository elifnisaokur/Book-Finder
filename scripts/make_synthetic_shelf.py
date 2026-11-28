"""Generate synthetic bookshelf images + ground truth for controlled experiments.

    python scripts/make_synthetic_shelf.py --out data/synthetic --sweep
creates one folder per condition (clean, tilt, noise, blur, illumination, ...)
"""

import argparse
from pathlib import Path

import _path  # noqa: F401

from bookfinder.synthetic import Degradation, make_sample, write_sample

SWEEP = {
    "clean":        Degradation(),
    "tilt_5":       Degradation(tilt_deg=5),
    "tilt_12":      Degradation(tilt_deg=-12),
    "noise_15":     Degradation(noise_sigma=15),
    "noise_30":     Degradation(noise_sigma=30),
    "blur_1.5":     Degradation(blur_sigma=1.5),
    "blur_3":       Degradation(blur_sigma=3.0),
    "illum_0.5":    Degradation(illum_strength=0.5),
    "dark_gamma":   Degradation(gamma=2.2, illum_strength=0.3),
    "combined":     Degradation(tilt_deg=6, noise_sigma=12, blur_sigma=1.0, illum_strength=0.4),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--n", type=int, default=5, help="images per condition")
    ap.add_argument("--sweep", action="store_true", help="all conditions; otherwise only 'clean'")
    args = ap.parse_args()
    conds = SWEEP if args.sweep else {"clean": SWEEP["clean"]}
    for name, d in conds.items():
        for i in range(args.n):
            img, ann = make_sample(seed=1000 + i, d=d)      # same shelves in every condition
            write_sample(Path(args.out) / name, f"{name}_{i:03d}", img, ann)
        print(f"{name}: {args.n} images")


if __name__ == "__main__":
    main()
