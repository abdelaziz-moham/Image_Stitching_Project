"""Drawing and saving SIFT keypoints (Phase 02).

Two outputs are produced here:

* a PNG per image with the keypoints drawn on it, saved to ``outputs/keypoints``
  (circle = location, radius = scale, line = orientation);
* matplotlib figures - a grid of all annotated images, a bar chart of the
  keypoint count per image, and the two experiment plots.

The module works for any number of images; nothing is fixed at three.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# Allow "python visualization/keypoints.py" as well as "from visualization import ..."
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import config
from feature_detector import FeatureSet


# --------------------------------------------------------------------------
# Drawing with OpenCV
# --------------------------------------------------------------------------
def to_bgr(image: np.ndarray) -> np.ndarray:
    """Any single/gray image -> 3-channel BGR, so colours can be drawn on it."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def draw_keypoints(
    image: np.ndarray,
    keypoints: Sequence[cv2.KeyPoint],
    rich: bool = config.RICH_KEYPOINTS,
    color: Tuple[int, int, int] = config.POINT_COLOR,
) -> np.ndarray:
    """Return a BGR copy of ``image`` with the keypoints drawn on it."""
    canvas = to_bgr(image).copy()
    if not keypoints:
        return canvas
    flags = cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS if rich else cv2.DRAW_MATCHES_FLAGS_DEFAULT
    return cv2.drawKeypoints(canvas, list(keypoints), None, color=color, flags=flags)


def annotated_image(feature_set: FeatureSet, image: np.ndarray, **kwargs) -> np.ndarray:
    """Annotated version of the image that produced ``feature_set``."""
    return draw_keypoints(image, feature_set.keypoints, **kwargs)


def save_keypoints_image(
    feature_set: FeatureSet,
    image: np.ndarray,
    out_dir: Path | str = config.KEYPOINT_DIR,
    **kwargs,
) -> Path:
    """Write one annotated PNG and return its path."""
    from preprocessing import save_image  # local import keeps the module standalone

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    annotated = annotated_image(feature_set, image, **kwargs)
    return save_image(out_dir / f"{Path(feature_set.name).stem}_keypoints.png", annotated)


def save_all_keypoints(
    feature_sets: Mapping[str, FeatureSet],
    images: Mapping[str, np.ndarray],
    out_dir: Path | str = config.KEYPOINT_DIR,
    **kwargs,
) -> List[Path]:
    """Annotate and save every image in the batch."""
    written: List[Path] = []
    for name, fs in feature_sets.items():
        if name not in images:
            continue
        written.append(save_keypoints_image(fs, images[name], out_dir=out_dir, **kwargs))
    return written


# --------------------------------------------------------------------------
# Matplotlib figures
# --------------------------------------------------------------------------
def _bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def figure_keypoint_grid(
    feature_sets: Mapping[str, FeatureSet],
    images: Mapping[str, np.ndarray],
    path: Optional[Path | str] = None,
    ncols: int = 3,
    title: str = "SIFT keypoints per image",
    dpi: int = config.FIGURE_DPI,
):
    """Grid of annotated images, each title carrying its keypoint count."""
    items = [(name, fs) for name, fs in feature_sets.items() if name in images]
    if not items:
        raise ValueError("no image/feature pairs to plot")

    ncols = max(1, min(ncols, len(items)))
    nrows = int(np.ceil(len(items) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.0 * nrows), squeeze=False)

    for ax in axes.ravel():
        ax.axis("off")

    for ax, (name, fs) in zip(axes.ravel(), items):
        annotated = draw_keypoints(images[name], fs.keypoints)
        ax.imshow(_bgr_to_rgb(annotated))
        ax.set_title(f"{name}\n{fs.n_keypoints} keypoints", fontsize=10)
        ax.axis("off")

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(f"saved figure: {path}")
    return fig


def plot_keypoint_counts(
    rows: Sequence[Mapping[str, object]],
    path: Optional[Path | str] = None,
    name_key: str = "image",
    title: str = "Keypoints detected per image",
    dpi: int = config.FIGURE_DPI,
):
    """Bar chart of keypoint counts."""
    labels = [str(r[name_key]) for r in rows]
    values = [int(r["keypoints"]) for r in rows]  # type: ignore[arg-type]

    fig, ax = plt.subplots(figsize=(max(6.0, 1.1 * len(labels) + 3), 4.2))
    bars = ax.bar(range(len(labels)), values, color=config.BAR_COLOR)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([lbl[:18] for lbl in labels], rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("keypoints")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, str(value), ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(f"saved figure: {path}")
    return fig


def plot_nfeatures_curve(
    rows: Sequence[Mapping[str, object]],
    path: Optional[Path | str] = None,
    title: str = "Effect of nfeatures on the number of keypoints",
    dpi: int = config.FIGURE_DPI,
):
    """Line plot for the nfeatures experiment.

    The x axis is categorical: ``nfeatures=0`` means "no cap", so it cannot sit
    on a numeric axis next to 200 and 500 without misleading the reader.
    """
    labels = ["all (0)" if int(r["nfeatures"]) == 0 else str(int(r["nfeatures"])) for r in rows]  # type: ignore[arg-type]
    ys = [int(r["keypoints"]) for r in rows]  # type: ignore[arg-type]
    xs = list(range(len(labels)))

    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.plot(xs, ys, marker="o", color=config.BAR_COLOR)
    for x, y in zip(xs, ys):
        ax.annotate(str(y), (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_xlabel("nfeatures (all = no cap)")
    ax.set_ylabel("keypoints kept")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(f"saved figure: {path}")
    return fig


def plot_robustness(
    rows: Sequence[Mapping[str, object]],
    path: Optional[Path | str] = None,
    title: str = "SIFT on different lighting and size",
    dpi: int = config.FIGURE_DPI,
):
    """Bar chart of keypoint counts for the lighting/size variants."""
    return plot_keypoint_counts(rows, path=path, name_key="variant", title=title, dpi=dpi)


def show_images(
    images: Mapping[str, np.ndarray],
    ncols: int = 3,
    title: str = "",
    figsize: Optional[Tuple[float, float]] = None,
):
    """Quick side-by-side viewer (used in the notebook before/after section)."""
    items = list(images.items())
    if not items:
        raise ValueError("nothing to show")
    ncols = max(1, min(ncols, len(items)))
    nrows = int(np.ceil(len(items) / ncols))
    if figsize is None:
        figsize = (5.2 * ncols, 3.8 * nrows)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, image) in zip(axes.ravel(), items):
        ax.imshow(_bgr_to_rgb(image), cmap=None if image.ndim == 3 else "gray")
        ax.set_title(name, fontsize=10)
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    # Smoke test: detect on whatever is in data/input and save the annotated PNGs.
    from image_loader import load_images
    from preprocessing import preprocess_records
    from feature_detector import SIFTDetector, extract_from_processed

    config.ensure_directories()
    processed = preprocess_records(load_images())
    feature_sets = extract_from_processed(processed, SIFTDetector())
    images = {name: item.image for name, item in processed.items()}
    for written in save_all_keypoints(feature_sets, images):
        print(f"saved {written}")
    figure_keypoint_grid(feature_sets, images, path=config.FIGURE_DIR / "keypoints_grid.png")
