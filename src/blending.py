"""Image blending (Phase 07).

What this module does
---------------------
* Takes images that Phase 06 already warped onto ONE canvas, together with
  their boolean validity masks (``AlignmentResult.warped`` / ``.masks``), and
  merges them into a single image.
* ``feather_blend``   - weighted average, weights = distance to the image border.
* ``multiband_blend`` - Burt-Adelson blending: every frequency band is mixed
  with its own, differently blurred, weight map.
* ``blend_images``    - picks one of the two by name.

Nothing is detected, matched, estimated or warped here. Masks are the only
source of truth about which pixels are real, so black pixels that lie *inside*
a mask are kept, and non-black junk *outside* a mask is ignored.

Inputs may be a list (``[img0, img1, ...]``) or a dict keyed by image index
(exactly what ``AlignmentResult.warped`` / ``.masks`` are).
"""

from __future__ import annotations

from typing import List, Mapping, Sequence, Tuple, Union

import cv2
import numpy as np

ImageSet = Union[Sequence[np.ndarray], Mapping[object, np.ndarray]]

BLEND_METHODS: Tuple[str, ...] = ("feather", "multiband")

# Smallest weight sum treated as "something is here" - avoids division by zero.
_EPS = 1e-8


class BlendingError(ValueError):
    """The images / masks handed to a blending function cannot be used."""


# --------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------
def prepare_inputs(
    images: ImageSet,
    masks: ImageSet,
    allow_pad: bool = True,
) -> Tuple[List[np.ndarray], List[np.ndarray], bool]:
    """Validate and normalise images and masks.

    Returns ``(images, masks, was_gray)`` where every image is ``uint8`` with
    shape (H, W, C), every mask is ``bool`` (H, W), and all of them share one
    size. Images of different size are padded (bottom/right, mask False) when
    ``allow_pad`` is true, otherwise an error is raised.
    """
    if isinstance(images, Mapping) != isinstance(masks, Mapping):
        raise BlendingError("images and masks must both be mappings or both be sequences")
    if isinstance(images, Mapping):
        if set(images) != set(masks):
            raise BlendingError("images and masks must use the same keys")
        keys = sorted(images)
        image_list = [images[k] for k in keys]
        mask_list = [masks[k] for k in keys]
    else:
        image_list, mask_list = list(images), list(masks)

    if not image_list:
        raise BlendingError("no images to blend")
    if len(image_list) != len(mask_list):
        raise BlendingError(f"{len(image_list)} images but {len(mask_list)} masks")

    clean_images: List[np.ndarray] = []
    clean_masks: List[np.ndarray] = []
    was_gray = True
    for n, (image, mask) in enumerate(zip(image_list, mask_list)):
        if not isinstance(image, np.ndarray) or image.ndim not in (2, 3) or image.size == 0:
            raise BlendingError(f"image {n} is not a non-empty 2-D or 3-D array")
        if image.ndim == 3:
            was_gray = False
        else:
            image = image[:, :, None]
        if image.shape[2] not in (1, 3):
            raise BlendingError(f"image {n} has {image.shape[2]} channels (need 1 or 3)")
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)

        if not isinstance(mask, np.ndarray):
            raise BlendingError(f"mask {n} is not an array")
        if mask.ndim == 3 and mask.shape[2] == 1:
            mask = mask[:, :, 0]
        if mask.ndim != 2 or mask.shape != image.shape[:2]:
            raise BlendingError(
                f"mask {n} has shape {mask.shape}, expected {image.shape[:2]} to match its image"
            )
        clean_images.append(image)
        clean_masks.append(mask != 0)

    if len({img.shape[2] for img in clean_images}) != 1:
        raise BlendingError("all images must have the same number of channels")

    sizes = {img.shape[:2] for img in clean_images}
    if len(sizes) > 1:
        if not allow_pad:
            raise BlendingError(f"images differ in size: {sorted(sizes)}")
        height = max(h for h, _ in sizes)
        width = max(w for _, w in sizes)
        for i, (img, msk) in enumerate(zip(clean_images, clean_masks)):
            pad = ((0, height - img.shape[0]), (0, width - img.shape[1]))
            clean_images[i] = np.pad(img, pad + ((0, 0),))
            clean_masks[i] = np.pad(msk, pad)
    return clean_images, clean_masks, was_gray


def union_mask(masks: Sequence[np.ndarray]) -> np.ndarray:
    """Pixels covered by at least one mask."""
    if len(masks) == 0:
        raise BlendingError("no masks given")
    arrays = [np.asarray(m) != 0 for m in masks]
    if len({a.shape for a in arrays}) != 1:
        raise BlendingError("masks must all have the same shape")
    return np.logical_or.reduce(arrays)


def _restore(image: np.ndarray, was_gray: bool) -> np.ndarray:
    return image[:, :, 0] if was_gray else image


def _hwc(image: np.ndarray) -> np.ndarray:
    """cv2 drops a trailing channel axis of size 1; put it back."""
    return image if image.ndim == 3 else image[:, :, None]


# --------------------------------------------------------------------------
# Weight maps
# --------------------------------------------------------------------------
def _distance_weight(mask: np.ndarray) -> np.ndarray:
    """Distance to the nearest invalid pixel, scaled so the image centre is 1.

    A 1-pixel zero border is added first so that the edge of the canvas counts
    as an image boundary too. Invalid pixels get weight 0.
    """
    if not mask.any():
        return np.zeros(mask.shape, np.float32)
    padded = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_5)[1:-1, 1:-1]
    return (dist / dist.max()).astype(np.float32)


def create_weight_maps(images: ImageSet, masks: ImageSet) -> List[np.ndarray]:
    """One float32 (H, W) weight map per image, in ``[0, 1]``.

    * 0 outside the mask (so empty / black regions never contribute);
    * small near the image border, 1 at the point farthest from any border.

    The border pixels of a warped image are often slightly dark because of
    bilinear interpolation against the empty background; their low weight
    keeps that darkening out of the overlap. A pixel covered by a single image
    keeps a positive weight, so it is never lost after normalisation.
    """
    _, mask_list, _ = prepare_inputs(images, masks)
    return [_distance_weight(m) for m in mask_list]


# --------------------------------------------------------------------------
# Feather blending
# --------------------------------------------------------------------------
def feather_blend(images: ImageSet, masks: ImageSet) -> np.ndarray:
    """Weighted average ``sum(W_i * I_i) / sum(W_i)`` over all images.

    Pixels covered by no mask come out black. Returns ``uint8`` with the shape
    of the (possibly padded) canvas.
    """
    image_list, mask_list, was_gray = prepare_inputs(images, masks)
    height, width, channels = image_list[0].shape

    numerator = np.zeros((height, width, channels), np.float32)
    denominator = np.zeros((height, width), np.float32)
    for image, mask in zip(image_list, mask_list):
        weight = _distance_weight(mask)
        numerator += image.astype(np.float32) * weight[:, :, None]
        denominator += weight

    covered = denominator > _EPS
    result = np.zeros_like(numerator)
    result[covered] = numerator[covered] / denominator[covered][:, None]
    return _restore(np.clip(np.rint(result), 0, 255).astype(np.uint8), was_gray)


# --------------------------------------------------------------------------
# Multi-band blending
# --------------------------------------------------------------------------
def _effective_levels(shape: Tuple[int, int], requested: int) -> int:
    """Number of pyramid levels the canvas can support (smallest level >= 8 px)."""
    deepest = int(np.floor(np.log2(max(1, min(shape))))) - 2
    return max(1, min(requested, deepest))


def _gaussian_pyramid(image: np.ndarray, levels: int) -> List[np.ndarray]:
    pyramid = [image]
    for _ in range(levels - 1):
        down = cv2.pyrDown(pyramid[-1])
        if pyramid[-1].ndim == 3 and down.ndim == 2:   # cv2 drops a size-1 channel axis
            down = down[:, :, None]
        pyramid.append(down)
    return pyramid


def _laplacian_pyramid(image: np.ndarray, levels: int) -> List[np.ndarray]:
    """Band-pass levels, finest first; the last entry is the low-pass residual."""
    gaussian = _gaussian_pyramid(image, levels)
    bands = []
    for fine, coarse in zip(gaussian[:-1], gaussian[1:]):
        up = cv2.pyrUp(coarse, dstsize=(fine.shape[1], fine.shape[0]))
        bands.append(fine - _hwc(up))
    bands.append(gaussian[-1])
    return bands


def _fill_invalid(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Paint every invalid pixel with the colour of its nearest valid pixel.

    Without this, the black outside an image would be treated as content by the
    pyramid and bleed into the overlap as a dark halo.
    """
    if mask.all() or not mask.any():
        return image
    invalid = (~mask).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(
        invalid, cv2.DIST_L2, cv2.DIST_MASK_5, labelType=cv2.DIST_LABEL_PIXEL
    )
    ys, xs = np.nonzero(mask)
    lut_y = np.zeros(int(labels.max()) + 1, np.int32)
    lut_x = np.zeros_like(lut_y)
    lut_y[labels[ys, xs]] = ys
    lut_x[labels[ys, xs]] = xs
    filled = image.copy()
    holes = ~mask
    filled[holes] = image[lut_y[labels[holes]], lut_x[labels[holes]]]
    return filled


def _assignment_masks(weights: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Give every pixel to the image whose weight there is highest (0/1 maps)."""
    stack = np.stack(weights)
    best = stack.argmax(axis=0)
    covered = stack.max(axis=0) > 0
    return [((best == i) & covered).astype(np.float32) for i in range(len(weights))]


def multiband_blend(images: ImageSet, masks: ImageSet, num_levels: int = 5) -> np.ndarray:
    """Laplacian-pyramid blending (Burt & Adelson), any number of images.

    1. Each pixel is assigned to the image with the largest feather weight.
    2. Per image: Laplacian pyramid of the (hole-filled) image and Gaussian
       pyramid of its assignment mask. Coarse levels have wide, soft masks, so
       low frequencies (brightness) mix over a wide area; fine levels have
       narrow masks, so detail stays sharp.
    3. Per level the weights are normalised (``sum(W_i) = 1``) and the bands
       are summed.
    4. The pyramid is collapsed back into one image.

    ``num_levels`` is lowered automatically for small canvases.
    """
    if not isinstance(num_levels, (int, np.integer)) or num_levels < 1:
        raise BlendingError(f"num_levels must be an integer >= 1, got {num_levels!r}")

    image_list, mask_list, was_gray = prepare_inputs(images, masks)
    height, width, channels = image_list[0].shape
    union = union_mask(mask_list)

    used = [i for i, m in enumerate(mask_list) if m.any()]
    if not used:
        return _restore(np.zeros((height, width, channels), np.uint8), was_gray)
    if len(used) == 1:                      # nothing to blend: keep the one image
        only = image_list[used[0]].copy()
        only[~union] = 0
        return _restore(only, was_gray)

    levels = _effective_levels((height, width), int(num_levels))
    weights = [_distance_weight(mask_list[i]) for i in used]
    assigned = _assignment_masks(weights)

    sum_bands: List[np.ndarray] = []
    sum_weights: List[np.ndarray] = []
    for i, assign in zip(used, assigned):
        filled = _fill_invalid(image_list[i], mask_list[i]).astype(np.float32)
        bands = _laplacian_pyramid(filled, levels)
        # A light blur keeps even the finest band from switching images abruptly.
        soft = cv2.GaussianBlur(assign, (0, 0), 1.0)
        weight_pyramid = _gaussian_pyramid(soft, levels)
        if not sum_bands:
            sum_bands = [np.zeros_like(b) for b in bands]
            sum_weights = [np.zeros(b.shape[:2], np.float32) for b in bands]
        for k in range(levels):
            sum_bands[k] += bands[k] * weight_pyramid[k][:, :, None]
            sum_weights[k] += weight_pyramid[k]

    blended = []
    for band, total in zip(sum_bands, sum_weights):
        ok = total > _EPS
        out = np.zeros_like(band)
        out[ok] = band[ok] / total[ok][:, None]
        blended.append(out)

    canvas = blended[-1]
    for k in range(levels - 2, -1, -1):
        up = cv2.pyrUp(canvas, dstsize=(blended[k].shape[1], blended[k].shape[0]))
        canvas = _hwc(up) + blended[k]

    result = np.clip(np.rint(canvas), 0, 255).astype(np.uint8)
    result[~union] = 0
    return _restore(result, was_gray)


# --------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------
def blend_images(
    images: ImageSet,
    masks: ImageSet,
    method: str = "feather",
    num_levels: int = 5,
) -> np.ndarray:
    """Blend aligned images with ``"feather"`` or ``"multiband"``."""
    name = method.lower() if isinstance(method, str) else method
    if name == "feather":
        return feather_blend(images, masks)
    if name == "multiband":
        return multiband_blend(images, masks, num_levels=num_levels)
    raise BlendingError(f"unknown blending method {method!r}; choose from {BLEND_METHODS}")
