"""Saving intermediate results (figures for the report and the live demo)."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def to_displayable(img: np.ndarray) -> np.ndarray:
    """bool / float / uint8 -> uint8 for saving (float images are min-max scaled)."""
    if img.dtype == bool:
        return img.astype(np.uint8) * 255
    if img.dtype != np.uint8:
        f = img.astype(np.float64)
        lo, hi = f.min(), f.max()
        return np.zeros(f.shape, np.uint8) if hi <= lo else ((f - lo) / (hi - lo) * 255).astype(np.uint8)
    return img


def save_image(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), to_displayable(img))


def plot_tilt_histogram(path: Path, info: dict) -> None:
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(info["centers"], info["hist"], width=info["centers"][1] - info["centers"][0],
           color="#9bb", label="weighted histogram")
    ax.plot(info["centers"], info["hist_smooth"], color="#c33", label="smoothed")
    ax.axvline(info["angle"], color="k", ls="--", label=f"tilt = {info['angle']:.1f} deg")
    ax.set_xlabel("gradient direction (deg, folded to [-90, 90))")
    ax.set_ylabel("sum of |grad f|")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_rows(path: Path, info: dict, deskewed: np.ndarray) -> None:
    """Row profile of the long vertical lines and the shelf rows found from it."""
    ys = np.arange(len(info["raw"]))
    fig, axes = plt.subplots(1, 2, figsize=(9, 6), sharey=True, gridspec_kw={"width_ratios": [3, 1]})
    axes[0].imshow(deskewed, cmap="gray", aspect="auto")
    axes[0].set_title("deskewed image with shelf rows")
    axes[1].plot(info["raw"], ys, color="#bbb", lw=0.8, label="profile")
    axes[1].plot(info["smooth"], ys, color="#c33", lw=1.2, label="smoothed")
    axes[1].axvline(info["thr"], color="k", ls="--", lw=0.8, label="high threshold")
    axes[1].axvline(info["thr_lo"], color="k", ls=":", lw=0.8, label="low threshold")
    for i, (y0, y1) in enumerate(info["rows"]):
        for ax in axes:
            ax.axhspan(y0, y1, color="#2c2", alpha=0.15)
        axes[0].text(4, y0 + 4, f"row {i}", color="#ff3", fontsize=9, va="top")
    axes[1].set_xlabel("long-line coverage of row y")
    axes[1].legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def plot_profile(path: Path, profiles: list, deskewed: np.ndarray) -> None:
    """Column profile of every shelf row and the spine boundaries found from it."""
    n = len(profiles)
    fig, axes = plt.subplots(1 + n, 1, figsize=(9, 3.5 + 1.4 * n), sharex=True,
                             gridspec_kw={"height_ratios": [3] + [1] * n}, squeeze=False)
    axes = axes[:, 0]
    axes[0].imshow(deskewed, cmap="gray", aspect="auto")
    axes[0].set_title("deskewed image with spine boundaries (per shelf row)")
    for i, prof in enumerate(profiles):
        y0, y1 = prof["y0"], prof["y1"]
        axes[0].plot([0, deskewed.shape[1] - 1], [y0, y0], color="#fc3", lw=0.6, ls="--")
        axes[0].plot([0, deskewed.shape[1] - 1], [y1, y1], color="#fc3", lw=0.6, ls="--")
        for x in prof["merged_bounds"]:
            axes[0].plot([x, x], [y0, y1], color="#2c2", lw=1)
        ax = axes[1 + i]
        ax.plot(prof["raw"], color="#bbb", lw=0.8, label="profile")
        ax.plot(prof["smooth"], color="#c33", lw=1.2, label="smoothed")
        ax.plot(prof["peaks"], prof["smooth"][prof["peaks"]], "go", ms=3, label="peaks")
        ax.set_ylabel(f"row {i}", fontsize=8)
    axes[1].legend(fontsize=7, loc="upper right")
    axes[-1].set_xlabel("column x")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def spine_montage(path: Path, stages: dict, title: str = "") -> None:
    keys = ["a_input", "b_median", "c_contrast", "d_sharpened", "e_binary"]
    fig, axes = plt.subplots(len(keys), 1, figsize=(8, 1.2 * len(keys)))
    for ax, k in zip(axes, keys):
        ax.imshow(stages[k], cmap="gray", vmin=0, vmax=255, aspect="auto")
        ax.set_ylabel(k[2:], rotation=0, ha="right", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    if title:
        axes[0].set_title(title, fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
