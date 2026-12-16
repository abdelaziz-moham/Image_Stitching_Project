"""Image loading and validation (Phase 01).

Responsibilities
----------------
* Find every image file inside a folder (any number of files, any order).
* Load each one safely: a missing, empty, corrupt or unsupported file must
  not stop the pipeline, it is reported and skipped.
* Unify the format so the rest of the pipeline always gets a plain
  ``uint8`` array with 1 (gray), 3 (BGR) channels.

Run this file directly to check a folder:

    python image_loader.py
    python image_loader.py --input-dir data/input
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

import config


# --------------------------------------------------------------------------
# Result object
# --------------------------------------------------------------------------
@dataclass
class ImageRecord:
    """One entry of a dataset: either a loaded image or the reason it failed."""

    path: Path
    name: str
    image: Optional[np.ndarray] = None
    reason: str = ""
    source_channels: int = 0
    source_dtype: str = ""

    # -- convenience ------------------------------------------------------
    @property
    def ok(self) -> bool:
        return self.image is not None

    @property
    def shape(self) -> Optional[Tuple[int, ...]]:
        return None if self.image is None else tuple(self.image.shape)

    @property
    def height(self) -> int:
        return 0 if self.image is None else int(self.image.shape[0])

    @property
    def width(self) -> int:
        return 0 if self.image is None else int(self.image.shape[1])

    def as_row(self) -> Dict[str, object]:
        """Flat dict, handy for printing a table or building a DataFrame."""
        return {
            "name": self.name,
            "status": "OK" if self.ok else "SKIPPED",
            "width": self.width,
            "height": self.height,
            "channels": self.source_channels,
            "dtype": self.source_dtype,
            "size_kb": round(self.path.stat().st_size / 1024, 1) if self.path.exists() else 0.0,
            "note": self.reason,
        }


# --------------------------------------------------------------------------
# Discovery
# --------------------------------------------------------------------------
def list_image_paths(
    directory: Path | str = config.INPUT_DIR,
    extensions: Sequence[str] = config.IMAGE_EXTENSIONS,
    recursive: bool = False,
) -> List[Path]:
    """Return every file in ``directory`` whose extension is an image one.

    Sorted by name so the run order is stable and reproducible.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"not a folder: {directory}")

    lowered = tuple(ext.lower() for ext in extensions)
    pattern = "**/*" if recursive else "*"
    paths = [
        p
        for p in directory.glob(pattern)
        if p.is_file() and p.suffix.lower() in lowered
    ]
    return sorted(paths, key=lambda p: p.name.lower())


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def _normalise_channels(image: np.ndarray) -> np.ndarray:
    """Force an image to 1 (gray) or 3 (BGR) channels, keeping uint8."""
    if image.ndim == 2:
        return image
    if image.ndim == 3:
        channels = image.shape[2]
        if channels == 1:
            return image[:, :, 0]
        if channels == 3:
            return image
        if channels == 4:            # BGRA -> BGR (alpha is not needed here)
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        if channels == 2:            # gray + alpha
            return image[:, :, 0]
    raise ValueError(f"unsupported channel layout: {image.shape}")


def _normalise_dtype(image: np.ndarray) -> np.ndarray:
    """Convert anything that is not uint8 into uint8 without losing range."""
    if image.dtype == np.uint8:
        return image
    if image.dtype == np.uint16:
        return (image / 257.0).round().astype(np.uint8)
    if np.issubdtype(image.dtype, np.floating):
        peak = float(np.nanmax(image)) if image.size else 0.0
        scale = 255.0 / peak if peak > 1.0 else 255.0
        return np.clip(image * scale, 0, 255).astype(np.uint8)
    return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def load_image(
    path: Path | str,
    min_side: int = config.MIN_IMAGE_SIDE,
) -> ImageRecord:
    """Load a single image and validate it.

    Never raises for a bad file: the returned record carries ``reason``
    instead, and ``record.ok`` is False.
    """
    path = Path(path)
    name = path.name

    if not path.exists():
        return ImageRecord(path, name, reason="file does not exist")
    if not path.is_file():
        return ImageRecord(path, name, reason="not a regular file")
    if path.stat().st_size == 0:
        return ImageRecord(path, name, reason="empty file (0 bytes)")

    # np.fromfile + imdecode instead of cv2.imread: imread fails on paths that
    # contain non-ASCII characters (Arabic folder names, for example).
    try:
        buffer = np.fromfile(str(path), dtype=np.uint8)
    except OSError as exc:
        return ImageRecord(path, name, reason=f"cannot read file: {exc}")

    image = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    if image is None:
        return ImageRecord(path, name, reason="not a decodable image (corrupt or unsupported)")
    if image.size == 0:
        return ImageRecord(path, name, reason="decoded to an empty array")

    source_channels = 1 if image.ndim == 2 else int(image.shape[2])
    source_dtype = str(image.dtype)

    try:
        image = _normalise_dtype(image)
        image = _normalise_channels(image)
    except ValueError as exc:
        return ImageRecord(path, name, reason=str(exc))

    height, width = image.shape[:2]
    if min(height, width) < min_side:
        return ImageRecord(
            path,
            name,
            reason=f"too small ({width}x{height}, minimum side {min_side}px)",
        )

    if float(image.std()) == 0.0:
        return ImageRecord(path, name, reason="flat image (no variation, nothing to detect)")

    return ImageRecord(
        path=path,
        name=name,
        image=np.ascontiguousarray(image),
        source_channels=source_channels,
        source_dtype=source_dtype,
    )


def load_images(
    directory: Path | str = config.INPUT_DIR,
    extensions: Sequence[str] = config.IMAGE_EXTENSIONS,
    recursive: bool = False,
    min_side: int = config.MIN_IMAGE_SIDE,
    verbose: bool = False,
) -> List[ImageRecord]:
    """Load every image found in ``directory``. Works for any file count."""
    paths = list_image_paths(directory, extensions=extensions, recursive=recursive)
    records = [load_image(p, min_side=min_side) for p in paths]
    if verbose:
        print(summarize(records))
    return records


def load_valid_images(
    directory: Path | str = config.INPUT_DIR,
    **kwargs,
) -> Dict[str, np.ndarray]:
    """Convenience wrapper: ``{name: image}`` for the files that loaded fine."""
    records = load_images(directory, **kwargs)
    return {r.name: r.image for r in records if r.ok}


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def summarize(records: Iterable[ImageRecord]) -> str:
    """Plain-text table of what loaded and what was skipped."""
    records = list(records)
    if not records:
        return "No image files found."

    header = f"{'name':<28}{'status':<10}{'width':>7}{'height':>8}{'ch':>4}  note"
    lines = [header, "-" * len(header)]
    for record in records:
        lines.append(
            f"{record.name[:27]:<28}"
            f"{'OK' if record.ok else 'SKIPPED':<10}"
            f"{record.width:>7}{record.height:>8}{record.source_channels:>4}  {record.reason}"
        )
    good = sum(1 for r in records if r.ok)
    lines.append("-" * len(header))
    lines.append(f"{good}/{len(records)} image(s) loaded, {len(records) - good} skipped.")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Load and validate a folder of images.")
    parser.add_argument("--input-dir", default=str(config.INPUT_DIR))
    parser.add_argument("--recursive", action="store_true")
    args = parser.parse_args()

    config.ensure_directories()
    records = load_images(args.input_dir, recursive=args.recursive)
    print(summarize(records))


if __name__ == "__main__":
    main()
