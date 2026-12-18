"""Final panorama composition (Phase 07).

Pipeline
--------
    Phase 06 (warped images + masks) -> blending.blend_images -> crop -> result

This module only glues the stages together and crops. Blending lives in
``blending.py``; warping and masks come from Phase 06 (``global_alignment`` /
``image_warper``) and are not recomputed here.

Cropping limitation
-------------------
The crop is the *bounding rectangle of the union of the valid masks*. It never
removes real content, but when the panorama outline is irregular (images
shifted up/down, rotated, or perspective-distorted) the rectangle still
contains black triangles in its corners. ``PanoramaResult.valid_fraction``
tells how much of the final rectangle is real content. Removing those corners
needs the largest inscribed rectangle, which trades away some real pixels;
that is deliberately left out of this first version.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from blending import BLEND_METHODS, ImageSet, blend_images, prepare_inputs, union_mask


@dataclass
class PanoramaResult:
    """The final panorama and how it was produced."""

    image: np.ndarray                      # cropped, uint8
    mask: np.ndarray                       # bool, valid pixels of ``image``
    crop_box: Tuple[int, int, int, int]    # (x, y, width, height) on the canvas
    canvas_size: Tuple[int, int]           # (width, height) before cropping
    method: str

    @property
    def size(self) -> Tuple[int, int]:
        """(width, height) of the final image."""
        return self.image.shape[1], self.image.shape[0]

    @property
    def valid_fraction(self) -> float:
        """Share of the final rectangle that is real image content (1.0 = no black left)."""
        return float(self.mask.mean()) if self.mask.size else 0.0


# --------------------------------------------------------------------------
# Cropping
# --------------------------------------------------------------------------
def find_crop_box(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """Bounding rectangle ``(x, y, w, h)`` of every valid pixel."""
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {mask.shape}")
    valid = (mask != 0).astype(np.uint8)
    if not valid.any():
        raise ValueError("cannot crop: the mask has no valid pixels")
    return tuple(int(v) for v in cv2.boundingRect(valid))  # type: ignore[return-value]


def crop_panorama(image: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Remove the black border around the valid region.

    ``mask`` is the union of the Phase 06 masks. If it is omitted, every pixel
    that is not pure black is considered valid (less reliable: genuinely black
    content at the edge would be cut).
    """
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
        raise ValueError("image must be a 2-D or 3-D numpy array")
    if mask is None:
        mask = image if image.ndim == 2 else image.any(axis=2)
    mask = np.asarray(mask)
    if mask.shape[:2] != image.shape[:2]:
        raise ValueError(f"mask shape {mask.shape} does not match image shape {image.shape[:2]}")
    x, y, w, h = find_crop_box(mask)
    return image[y:y + h, x:x + w].copy()


# --------------------------------------------------------------------------
# Composition
# --------------------------------------------------------------------------
def create_panorama(
    images: ImageSet,
    masks: ImageSet,
    blending_method: str = "feather",
    num_levels: int = 5,
    crop: bool = True,
) -> PanoramaResult:
    """Blend aligned images and crop the result.

    ``images`` / ``masks`` are the Phase 06 outputs (lists, or dicts keyed by
    image index). Set ``crop=False`` to keep the full canvas.
    """
    if blending_method not in BLEND_METHODS:
        raise ValueError(f"blending_method must be one of {BLEND_METHODS}, got {blending_method!r}")

    image_list, mask_list, was_gray = prepare_inputs(images, masks)
    blended = blend_images(image_list, mask_list, blending_method, num_levels)
    if was_gray and blended.ndim == 3:
        blended = blended[:, :, 0]
    valid = union_mask(mask_list)
    canvas_size = (blended.shape[1], blended.shape[0])

    if crop:
        x, y, w, h = find_crop_box(valid)
        blended, valid = blended[y:y + h, x:x + w].copy(), valid[y:y + h, x:x + w].copy()
    else:
        x, y, w, h = 0, 0, canvas_size[0], canvas_size[1]
    return PanoramaResult(blended, valid, (x, y, w, h), canvas_size, blending_method)


def create_panorama_from_alignment(
    alignment,
    blending_method: str = "feather",
    num_levels: int = 5,
    crop: bool = True,
) -> PanoramaResult:
    """Phase 06 -> Phase 07 in one call.

    ``alignment`` is the ``AlignmentResult`` returned by
    ``global_alignment.align_images``; only its ``warped`` and ``masks`` dicts
    are read. Images Phase 06 skipped are not in those dicts, so they are
    left out automatically.
    """
    try:
        warped, masks = alignment.warped, alignment.masks
    except AttributeError as exc:
        raise TypeError("alignment must provide .warped and .masks (an AlignmentResult)") from exc
    return create_panorama(warped, masks, blending_method, num_levels, crop)
