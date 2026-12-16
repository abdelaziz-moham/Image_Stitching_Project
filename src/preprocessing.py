"""Pre-processing: unify image format before feature detection (Phase 01).

The rest of the pipeline expects one thing: a ``uint8`` grayscale image of a
reasonable size. This module turns whatever the loader produced into that
shape, and keeps track of the scale factor so results can be mapped back to
the original image later.

Run directly for a quick check:

    python preprocessing.py
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

import config
from image_loader import ImageRecord, load_images, summarize


@dataclass
class ProcessedImage:
    """A pre-processed image plus the information needed to trace it back."""

    name: str
    image: np.ndarray                 # uint8, grayscale by default
    original_shape: Tuple[int, int]   # (height, width) before any change
    scale: float = 1.0                # resize factor that was applied
    grayscale: bool = True

    @property
    def shape(self) -> Tuple[int, int]:
        return tuple(self.image.shape[:2])  # type: ignore[return-value]

    def as_row(self) -> Dict[str, object]:
        oh, ow = self.original_shape
        nh, nw = self.shape
        return {
            "name": self.name,
            "original": f"{ow}x{oh}",
            "processed": f"{nw}x{nh}",
            "scale": round(self.scale, 3),
            "channels": 1 if self.image.ndim == 2 else self.image.shape[2],
        }


# --------------------------------------------------------------------------
# Individual steps
# --------------------------------------------------------------------------
def to_grayscale(image: np.ndarray) -> np.ndarray:
    """BGR (or BGRA, or already gray) -> single-channel uint8."""
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def resize_max_width(
    image: np.ndarray,
    max_width: int = config.MAX_WIDTH,
) -> Tuple[np.ndarray, float]:
    """Down-scale so the width is at most ``max_width``. Never up-scales.

    Returns the image and the scale factor that was used.
    """
    height, width = image.shape[:2]
    if max_width <= 0 or width <= max_width:
        return image, 1.0
    scale = max_width / float(width)
    new_size = (max_width, max(1, int(round(height * scale))))
    resized = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
    return resized, scale


def apply_clahe(
    gray: np.ndarray,
    clip_limit: float = config.CLAHE_CLIP_LIMIT,
    tile_grid: Tuple[int, int] = config.CLAHE_TILE_GRID,
) -> np.ndarray:
    """Local contrast equalisation - helps when the views differ in lighting."""
    if gray.ndim != 2:
        gray = to_grayscale(gray)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tuple(tile_grid))
    return clahe.apply(gray)


def preprocess_image(
    image: np.ndarray,
    name: str = "image",
    max_width: int = config.MAX_WIDTH,
    grayscale: bool = config.CONVERT_TO_GRAYSCALE,
    use_clahe: bool = config.USE_CLAHE,
) -> ProcessedImage:
    """Full Phase 01 preparation for one image."""
    original_shape = tuple(image.shape[:2])

    # 1. colour -> gray (SIFT works on intensity only)
    work = to_grayscale(image) if grayscale else image

    # 2. size limit
    work, scale = resize_max_width(work, max_width=max_width)

    # 3. optional contrast equalisation
    if use_clahe and work.ndim == 2:
        work = apply_clahe(work)

    # 4. guarantee uint8 and contiguous memory for OpenCV
    if work.dtype != np.uint8:
        work = np.clip(work, 0, 255).astype(np.uint8)

    return ProcessedImage(
        name=name,
        image=np.ascontiguousarray(work),
        original_shape=original_shape,  # type: ignore[arg-type]
        scale=scale,
        grayscale=grayscale,
    )


def preprocess_records(
    records: Iterable[ImageRecord],
    **kwargs,
) -> Dict[str, ProcessedImage]:
    """Pre-process every successfully loaded record. Skips the failed ones."""
    processed: Dict[str, ProcessedImage] = {}
    for record in records:
        if not record.ok:
            continue
        processed[record.name] = preprocess_image(record.image, name=record.name, **kwargs)
    return processed


def preprocess_directory(directory: Path | str = config.INPUT_DIR, **kwargs) -> Dict[str, ProcessedImage]:
    """Load and pre-process a whole folder in one call."""
    return preprocess_records(load_images(directory), **kwargs)


# --------------------------------------------------------------------------
# Saving
# --------------------------------------------------------------------------
def save_image(path: Path | str, image: np.ndarray, quality: int = config.JPEG_QUALITY) -> Path:
    """Write an image, creating the parent folder if needed.

    Uses imencode + tofile so non-ASCII paths work, and so the output format
    follows the file extension.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower() or ".png"
    params: List[int] = []
    if suffix in (".jpg", ".jpeg"):
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    elif suffix == ".png":
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 3]

    ok, buffer = cv2.imencode(suffix, image, params)
    if not ok:
        raise IOError(f"could not encode image for {path}")
    buffer.tofile(str(path))
    return path


def save_processed(processed: Dict[str, ProcessedImage], out_dir: Path | str = config.GRAYSCALE_DIR) -> List[Path]:
    """Save the prepared grayscale images as PNG (lossless, no extra blur)."""
    out_dir = Path(out_dir)
    written: List[Path] = []
    for name, item in processed.items():
        written.append(save_image(out_dir / f"{Path(name).stem}_gray.png", item.image))
    return written


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-process a folder of images.")
    parser.add_argument("--input-dir", default=str(config.INPUT_DIR))
    parser.add_argument("--max-width", type=int, default=config.MAX_WIDTH)
    parser.add_argument("--save", action="store_true", help="write the grayscale copies to outputs/grayscale")
    args = parser.parse_args()

    config.ensure_directories()
    records = load_images(args.input_dir)
    print(summarize(records))

    processed = preprocess_records(records, max_width=args.max_width)
    print(f"\n{'name':<28}{'original':>12}{'processed':>12}{'scale':>8}")
    print("-" * 60)
    for item in processed.values():
        row = item.as_row()
        print(f"{row['name'][:27]:<28}{row['original']:>12}{row['processed']:>12}{row['scale']:>8}")

    if args.save:
        for path in save_processed(processed):
            print(f"saved {path}")


if __name__ == "__main__":
    main()
