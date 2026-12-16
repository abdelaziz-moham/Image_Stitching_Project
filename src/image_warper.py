"""Warping images into a common frame (Phase 04, extended in Phase 06).

What this module does
---------------------
* Works out the canvas that fits every image once each one is mapped by its
  matrix: the four corners of every image are projected, the min/max of all of
  them gives the canvas, and a translation T moves everything into positive
  coordinates so nothing is cropped.
* Warps an image with ``cv2.warpPerspective`` and returns the mask of where it
  actually landed, which is what tells later stages where the valid pixels are.
* Aligns a pair of images into one picture, averaging the overlap 50/50 - sharp
  overlap means the homography is good, ghosting means it is not. Real blending
  is Phase 07.
* Draws the border of one image inside another, as a visual check on the matrix.

Phase 04 uses this for a single pair. Phase 06 calls the same functions with the
global transforms of every image instead of just two.

Run directly for a quick check on a pair from ``data/input``:

    python image_warper.py
    python image_warper.py --save
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

import config
from feature_matcher import (
    DEFAULT_MATCH,
    color_images,
    match_pair,
    prepare_features,
    rank_pairs,
)
from homography import DEFAULT_HOMOGRAPHY, estimate_homography
from preprocessing import save_image

# The outline is drawn in blue so it reads as a marker, not as image content (BGR).
BLUE: Tuple[int, int, int] = (255, 120, 0)

# A canvas bigger than this means the homography is nonsense, not a panorama.
MAX_CANVAS_PIXELS: int = 100_000_000

# --------------------------------------------------------------------------
# Result object
# --------------------------------------------------------------------------
@dataclass
class WarpResult:
    """The images mapped onto one canvas, plus what is where on it."""

    preview: np.ndarray          # every image combined, overlap averaged
    warped_a: np.ndarray
    warped_b: np.ndarray
    mask_a: np.ndarray
    mask_b: np.ndarray
    translation: np.ndarray      # T, applied so no coordinate is negative
    size: Tuple[int, int]        # (width, height) of the canvas

    @property
    def overlap_pixels(self) -> int:
        return int((self.mask_a & self.mask_b).sum())

    @property
    def width(self) -> int:
        return self.size[0]

    @property
    def height(self) -> int:
        return self.size[1]

# --------------------------------------------------------------------------
# Canvas
# --------------------------------------------------------------------------
def corners_of(image: np.ndarray) -> np.ndarray:
    """The four image corners as a (4, 1, 2) float32 array."""
    height, width = image.shape[:2]
    return np.float32([[0, 0], [width, 0], [width, height], [0, height]]).reshape(-1, 1, 2)


def compute_canvas(
    images: Sequence[np.ndarray],
    matrices: Sequence[np.ndarray],
    max_canvas_pixels: int = MAX_CANVAS_PIXELS,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Bounding canvas for images mapped by their matrices. Returns (T, (w, h))."""
    points = np.vstack([
        cv2.perspectiveTransform(corners_of(image), matrix)
        for image, matrix in zip(images, matrices)
    ]).reshape(-1, 2)
    x_min, y_min = np.floor(points.min(axis=0)).astype(int)
    x_max, y_max = np.ceil(points.max(axis=0)).astype(int)
    width, height = int(x_max - x_min), int(y_max - y_min)
    if width <= 0 or height <= 0 or width * height > max_canvas_pixels:
        raise ValueError(f"unreasonable canvas {width}x{height} - the homography is probably bad")
    translation = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], dtype=np.float64)
    return translation, (width, height)

# --------------------------------------------------------------------------
# Warping
# --------------------------------------------------------------------------
def warp_with_mask(
    image: np.ndarray,
    matrix: np.ndarray,
    size: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Warp one image and return it with the mask of where it actually landed."""
    warped = cv2.warpPerspective(image, matrix, size)
    mask = cv2.warpPerspective(np.full(image.shape[:2], 255, np.uint8), matrix, size) > 0
    return warped, mask


def warp_pair(
    image_a: np.ndarray,
    image_b: np.ndarray,
    matrix: np.ndarray,
    max_canvas_pixels: int = MAX_CANVAS_PIXELS,
) -> WarpResult:
    """Align A into B's frame on a canvas that fits both.

    The overlap is averaged 50/50: a sharp overlap means good alignment,
    ghosting means the homography is off. Real blending is Phase 07.
    """
    translation, size = compute_canvas([image_a, image_b], [matrix, np.eye(3)], max_canvas_pixels)
    warped_a, mask_a = warp_with_mask(image_a, translation @ matrix, size)
    warped_b, mask_b = warp_with_mask(image_b, translation, size)

    preview = np.zeros_like(warped_a)
    only_a, only_b, both = mask_a & ~mask_b, mask_b & ~mask_a, mask_a & mask_b
    preview[only_a] = warped_a[only_a]
    preview[only_b] = warped_b[only_b]
    preview[both] = (0.5 * warped_a[both] + 0.5 * warped_b[both]).astype(np.uint8)

    return WarpResult(preview, warped_a, warped_b, mask_a, mask_b, translation, size)


def outline_inside(image_b: np.ndarray, image_a: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Image B with the border of image A drawn where it lands inside it."""
    outline = image_b.copy()
    box = cv2.perspectiveTransform(corners_of(image_a), matrix).astype(np.int32)
    cv2.polylines(outline, [box], True, BLUE, 3, cv2.LINE_AA)
    return outline

# --------------------------------------------------------------------------
# Saving
# --------------------------------------------------------------------------
def save_alignment(warp: WarpResult, folder: Optional[Path | str] = None) -> List[Path]:
    """Write the aligned preview and the warped layer A into outputs/alignment."""
    out = Path(folder) if folder is not None else config.WARP_DIR
    written = [save_image(out / "aligned_preview.png", warp.preview)]
    written.append(save_image(out / "warped_A.png", warp.warped_a))
    return written


def save_outline(outline: np.ndarray, folder: Optional[Path | str] = None) -> Path:
    """Write the outline check into outputs/alignment."""
    out = Path(folder) if folder is not None else config.WARP_DIR
    return save_image(out / "outline.png", outline)

# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Warp a matched pair onto one canvas (Phase 04).")
    parser.add_argument("--input-dir", default=str(config.INPUT_DIR))
    parser.add_argument("--image-a", default="", help="name of image A (default: best overlapping pair)")
    parser.add_argument("--image-b", default="", help="name of image B")
    parser.add_argument("--save", action="store_true", help="write the warped images to outputs/alignment")
    args = parser.parse_args()

    config.ensure_directories()
    records, processed, features = prepare_features(args.input_dir)
    print(f"{len(processed)} image(s) prepared from {Path(args.input_dir)}")
    if len(features) < 2:
        print("Need at least 2 usable images to warp anything.")
        return

    scores = rank_pairs(features, DEFAULT_MATCH)
    if args.image_a and args.image_b:
        name_a, name_b = args.image_a, args.image_b
    else:
        name_a, name_b = scores[0].name_a, scores[0].name_b
    print(f"pair          : {name_a} -> {name_b}")

    result = match_pair(features[name_a], features[name_b], DEFAULT_MATCH)
    homography = estimate_homography(
        features[name_a], features[name_b], result, DEFAULT_HOMOGRAPHY,
        image_shape=processed[name_a].shape,
    )
    print(f"homography    : accepted={homography.success} "
          f"inliers={homography.n_inliers}/{homography.n_matches}")
    if not homography.success:
        print(f"nothing to warp ({homography.reason})")
        return

    colors = color_images(records, processed)
    warp = warp_pair(colors[name_a], colors[name_b], homography.matrix)
    print(f"canvas        : {warp.width}x{warp.height} px, overlap {warp.overlap_pixels} px")

    outline = outline_inside(colors[name_b], colors[name_a], homography.matrix)
    if args.save:
        print(f"saved {save_outline(outline)}")
        for path in save_alignment(warp):
            print(f"saved {path}")


if __name__ == "__main__":
    main()
