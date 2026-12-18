"""Tests for Phase 07 - blending and automatic cropping.

Run with:

    python -m pytest tests -q

Everything is synthetic: flat-colour or random images with hand-made masks, so
no image files, SIFT or earlier phases are needed.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from blending import (  # noqa: E402
    BlendingError,
    blend_images,
    create_weight_maps,
    feather_blend,
    multiband_blend,
    union_mask,
)
from panorama import (  # noqa: E402
    crop_panorama,
    create_panorama,
    create_panorama_from_alignment,
    find_crop_box,
)

METHODS = ("feather", "multiband")
H, W = 80, 200


def layer(value, x0, x1, y0=0, y1=H, junk=0):
    """A canvas-sized flat image that is only valid inside the given box."""
    image = np.full((H, W, 3), junk, np.uint8)
    mask = np.zeros((H, W), bool)
    image[y0:y1, x0:x1] = value
    mask[y0:y1, x0:x1] = True
    return image, mask


def two_layers():
    a, ma = layer(50, 0, 120)
    b, mb = layer(200, 80, 200)
    return [a, b], [ma, mb]


# 1. two overlapping images --------------------------------------------------
@pytest.mark.parametrize("method", METHODS)
def test_two_overlapping_images_keep_their_own_colours_and_mix_in_the_overlap(method):
    images, masks = two_layers()
    out = blend_images(images, masks, method)

    assert abs(int(out[40, 5, 0]) - 50) <= 1       # only A
    assert abs(int(out[40, 195, 0]) - 200) <= 1    # only B
    overlap = out[40, 80:120, 0].astype(int)
    assert overlap.min() >= 45 and overlap.max() <= 205
    assert overlap[-1] > overlap[0]                # moves from A towards B


def test_feather_overlap_is_monotonic_from_a_to_b():
    images, masks = two_layers()
    row = feather_blend(images, masks)[40, :, 0].astype(int)
    assert np.all(np.diff(row[80:120]) >= 0)


# 2. three or more images ----------------------------------------------------
@pytest.mark.parametrize("method", METHODS)
def test_three_images_cover_the_whole_canvas(method):
    parts = [layer(60, 0, 90), layer(120, 70, 140), layer(180, 120, 200)]
    out = blend_images([p[0] for p in parts], [p[1] for p in parts], method)

    assert out.shape == (H, W, 3)
    assert abs(int(out[40, 5, 0]) - 60) <= 1
    assert abs(int(out[40, 100, 0]) - 120) <= 30
    assert abs(int(out[40, 195, 0]) - 180) <= 1
    assert out.min() >= 55 and out.max() <= 185


@pytest.mark.parametrize("method", METHODS)
def test_four_images_and_dict_input_match_list_input(method):
    parts = [layer(40 * (i + 1), 45 * i, 45 * i + 70) for i in range(4)]
    as_list = blend_images([p[0] for p in parts], [p[1] for p in parts], method)
    as_dict = blend_images({i: p[0] for i, p in enumerate(parts)},
                           {i: p[1] for i, p in enumerate(parts)}, method)
    assert np.array_equal(as_list, as_dict)


# 3. masks are respected ------------------------------------------------------
@pytest.mark.parametrize("method", METHODS)
def test_pixels_outside_the_mask_never_leak_in(method):
    a, ma = layer(100, 0, 120, junk=255)   # white junk outside the mask
    b, mb = layer(100, 80, 200, junk=255)
    out = blend_images([a, b], [ma, mb], method)
    assert int(np.abs(out.astype(int) - 100).max()) <= 1


@pytest.mark.parametrize("method", METHODS)
def test_black_pixels_inside_a_mask_are_real_content(method):
    image, mask = layer(0, 0, 120)         # genuinely black, but valid
    other, other_mask = layer(200, 120, 200)
    out = blend_images([image, other], [mask, other_mask], method)
    assert out[40, 10, 0] <= 1
    assert out[40, 190, 0] >= 199


@pytest.mark.parametrize("method", METHODS)
def test_uncovered_pixels_are_black(method):
    a, ma = layer(150, 0, 100)
    out = blend_images([a], [ma], method)
    assert out[:, 100:].max() == 0
    assert out[40, 50, 0] == 150


def test_weight_maps_are_zero_outside_and_small_near_the_border():
    images, masks = two_layers()
    weights = create_weight_maps(images, masks)

    assert [w.shape for w in weights] == [(H, W), (H, W)]
    assert weights[0][:, 120:].max() == 0
    assert weights[0].max() == pytest.approx(1.0)
    assert weights[0][40, 0] < weights[0][40, 50]      # border < centre
    assert weights[0][40, 118] < weights[0][40, 60]    # inner seam border too
    assert weights[0][masks[0]].min() > 0              # single coverage never lost


# 4 + 5. empty masks, no division by zero ------------------------------------
@pytest.mark.parametrize("method", METHODS)
def test_an_empty_mask_is_ignored(method):
    a, ma = layer(90, 0, 200)
    b = np.full((H, W, 3), 255, np.uint8)
    empty = np.zeros((H, W), bool)
    out = blend_images([a, b], [ma, empty], method)
    assert int(np.abs(out.astype(int) - 90).max()) <= 1


@pytest.mark.parametrize("method", METHODS)
def test_all_masks_empty_gives_black_without_warnings(method):
    images = [np.full((H, W, 3), 255, np.uint8)] * 2
    masks = [np.zeros((H, W), bool)] * 2
    with np.errstate(all="raise"):
        out = blend_images(images, masks, method)
    assert out.shape == (H, W, 3) and out.max() == 0


@pytest.mark.parametrize("method", METHODS)
def test_disjoint_images_do_not_divide_by_zero(method):
    a, ma = layer(70, 0, 50)
    b, mb = layer(210, 150, 200)
    with np.errstate(all="raise"):
        out = blend_images([a, b], [ma, mb], method)
    assert out[40, 25, 0] == pytest.approx(70, abs=1)
    assert out[40, 175, 0] == pytest.approx(210, abs=1)
    assert out[:, 60:140].max() == 0


# 6 + 7. valid output --------------------------------------------------------
@pytest.mark.parametrize("method", METHODS)
def test_random_textures_blend_to_valid_uint8(method):
    rng = np.random.default_rng(1)
    images, masks = [], []
    for x0, x1 in ((0, 110), (60, 160), (100, 190)):
        image = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
        mask = np.zeros((H, W), bool)
        mask[:, x0:x1] = True
        images.append(image)
        masks.append(mask)
    out = blend_images(images, masks, method)
    assert out.dtype == np.uint8 and out.shape == (H, W, 3)
    assert out[~union_mask(masks)].max() == 0


def test_multiband_has_no_overshoot_on_a_brightness_step():
    a, ma = layer(80, 0, 130)
    b, mb = layer(160, 70, 200)
    out = multiband_blend([a, b], [ma, mb], num_levels=5)
    assert out.min() >= 78 and out.max() <= 162


def test_multiband_level_count_adapts_to_tiny_canvases():
    a = np.full((20, 24, 3), 100, np.uint8)
    m = np.ones((20, 24), bool)
    out = multiband_blend([a, a], [m, m], num_levels=10)
    assert out.shape == (20, 24, 3)
    assert int(np.abs(out.astype(int) - 100).max()) <= 1


def test_grayscale_images_are_supported_and_stay_grayscale():
    a, ma = layer(50, 0, 120)
    b, mb = layer(200, 80, 200)
    gray = [a[:, :, 0], b[:, :, 0]]
    for method in METHODS:
        assert blend_images(gray, [ma, mb], method).shape == (H, W)
    assert create_panorama(gray, [ma, mb]).image.ndim == 2


def test_images_of_different_size_are_padded_to_a_common_canvas():
    small = np.full((50, 100, 3), 80, np.uint8)
    big = np.full((80, 200, 3), 160, np.uint8)
    masks = [np.ones((50, 100), bool), np.ones((80, 200), bool)]
    for method in METHODS:
        assert blend_images([small, big], masks, method).shape == (80, 200, 3)


# 8 + 9. cropping and dimensions --------------------------------------------
def test_crop_removes_the_black_border_and_nothing_else():
    image = np.zeros((100, 150, 3), np.uint8)
    mask = np.zeros((100, 150), bool)
    image[20:70, 30:120] = 123
    mask[20:70, 30:120] = True

    cropped = crop_panorama(image, mask)

    assert find_crop_box(mask) == (30, 20, 90, 50)
    assert cropped.shape == (50, 90, 3)
    assert np.all(cropped == 123)


def test_crop_without_a_mask_uses_non_black_pixels():
    image = np.zeros((60, 60, 3), np.uint8)
    image[10:30, 5:40] = 9
    assert crop_panorama(image).shape == (20, 35, 3)


def test_bounding_rectangle_keeps_valid_pixels_on_an_irregular_outline():
    # Second image is shifted down: the union is a staircase, not a rectangle.
    a, ma = layer(100, 0, 120, 0, 60)
    b, mb = layer(100, 80, 200, 20, 80)
    result = create_panorama([a, b], [ma, mb], "feather")

    assert result.crop_box == (0, 0, W, H)                     # nothing cut
    assert result.mask.sum() == union_mask([ma, mb]).sum()     # every valid pixel kept
    assert 0.79 < result.valid_fraction < 1.0                  # black corners remain


@pytest.mark.parametrize("method", METHODS)
def test_panorama_dimensions_and_uncropped_canvas(method):
    a, ma = layer(80, 10, 120, 5, 70)
    b, mb = layer(160, 90, 190, 5, 70)
    cropped = create_panorama([a, b], [ma, mb], method)
    full = create_panorama([a, b], [ma, mb], method, crop=False)

    assert cropped.crop_box == (10, 5, 180, 65)
    assert cropped.size == (180, 65) and cropped.image.shape == (65, 180, 3)
    assert cropped.mask.shape == (65, 180) and cropped.valid_fraction == 1.0
    assert full.image.shape == (H, W, 3) and full.canvas_size == (W, H)


def test_create_panorama_from_alignment_reads_phase_06_dicts_and_skips_missing():
    a, ma = layer(70, 0, 120)
    b, mb = layer(190, 80, 200)
    alignment = SimpleNamespace(warped={0: a, 2: b}, masks={0: ma, 2: mb}, skipped=[1])
    result = create_panorama_from_alignment(alignment, "multiband")
    assert result.image.shape == (H, W, 3) and result.method == "multiband"


# 10. invalid input ----------------------------------------------------------
def test_invalid_inputs_raise_meaningful_errors():
    a, ma = layer(100, 0, 100)
    with pytest.raises(BlendingError, match="no images"):
        feather_blend([], [])
    with pytest.raises(BlendingError, match="1 images but 2 masks"):
        feather_blend([a], [ma, ma])
    with pytest.raises(BlendingError, match="expected"):
        feather_blend([a], [ma[:10]])
    with pytest.raises(BlendingError, match="not a non-empty"):
        feather_blend(["not an image"], [ma])
    with pytest.raises(BlendingError, match="channels"):
        feather_blend([np.zeros((H, W, 4), np.uint8)], [ma])
    with pytest.raises(BlendingError, match="same number of channels"):
        feather_blend([a, a[:, :, 0]], [ma, ma])
    with pytest.raises(BlendingError, match="unknown blending method"):
        blend_images([a], [ma], "poisson")
    with pytest.raises(BlendingError, match="num_levels"):
        multiband_blend([a], [ma], num_levels=0)
    with pytest.raises(BlendingError, match="same keys"):
        feather_blend({0: a}, {1: ma})
    with pytest.raises(ValueError, match="blending_method"):
        create_panorama([a], [ma], "poisson")
    with pytest.raises(ValueError, match="no valid pixels"):
        crop_panorama(a, np.zeros((H, W), bool))
    with pytest.raises(ValueError, match="does not match"):
        crop_panorama(a, ma[:5])
    with pytest.raises(TypeError, match="AlignmentResult"):
        create_panorama_from_alignment(object())
