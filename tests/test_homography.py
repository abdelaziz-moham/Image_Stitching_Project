"""Tests for Phase 04 - homography estimation.

Run with:

    python -m pytest tests -q

The homography is tested on synthetic keypoints: their positions are known
exactly, so the recovered matrix can be checked against the transform that was
applied, with no image files and no SIFT needed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from feature_detector import FeatureSet  # noqa: E402
from feature_matcher import MatchResult  # noqa: E402
from homography import DEFAULT_HOMOGRAPHY, estimate_homography  # noqa: E402
from image_warper import corners_of, outline_inside, warp_pair  # noqa: E402


def features_from(points, name: str) -> FeatureSet:
    """A FeatureSet whose keypoints sit at known positions."""
    keypoints = tuple(cv2.KeyPoint(float(x), float(y), 4.0) for x, y in points)
    descriptors = np.zeros((len(points), 128), np.float32)
    return FeatureSet(name=name, keypoints=keypoints, descriptors=descriptors, image_shape=(400, 400))


def identity_matches(count: int) -> tuple:
    """Match i of A against keypoint i of B."""
    return tuple(cv2.DMatch(i, i, 0.0) for i in range(count))


def matched_pair(transform, count: int = 60, seed: int = 11):
    """Two feature sets related by ``transform``, plus their matches."""
    rng = np.random.default_rng(seed)
    points_a = rng.uniform(40, 360, size=(count, 2))
    homogeneous = np.hstack([points_a, np.ones((count, 1))])
    projected = (transform @ homogeneous.T).T
    points_b = projected[:, :2] / projected[:, 2:3]

    features_a = features_from(points_a, "a")
    features_b = features_from(points_b, "b")
    result = MatchResult("a", "b", identity_matches(count), count, "flann", 0.7)
    return features_a, features_b, result


def test_recovers_a_known_translation():
    translation = np.array([[1.0, 0.0, 30.0], [0.0, 1.0, -12.0], [0.0, 0.0, 1.0]])
    features_a, features_b, result = matched_pair(translation)

    homography = estimate_homography(features_a, features_b, result, DEFAULT_HOMOGRAPHY)

    assert homography.success is True
    assert homography.n_inliers == result.n_good
    # RANSAC samples four points, so the fit is exact to rounding, not to the bit.
    assert abs(homography.matrix[0, 2] - 30.0) < 1e-3
    assert abs(homography.matrix[1, 2] + 12.0) < 1e-3
    assert homography.mean_error_px < 1e-3


def test_too_few_matches_are_rejected_before_ransac():
    features_a, features_b, result = matched_pair(np.eye(3), count=4)

    homography = estimate_homography(features_a, features_b, result, DEFAULT_HOMOGRAPHY)

    assert homography.success is False
    assert homography.matrix is None
    assert "matches" in homography.reason


def test_an_absurd_scale_change_is_rejected():
    wild = np.array([[40.0, 0.0, 0.0], [0.0, 40.0, 0.0], [0.0, 0.0, 1.0]])
    features_a, features_b, result = matched_pair(wild)

    homography = estimate_homography(features_a, features_b, result, DEFAULT_HOMOGRAPHY)

    assert homography.success is False
    assert homography.reason in ("extreme scale change", "extreme perspective")


def test_inlier_ratio_counts_only_agreeing_matches():
    translation = np.array([[1.0, 0.0, 25.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    features_a, features_b, result = matched_pair(translation, count=50)

    # Corrupt five matches by pointing them at unrelated keypoints.
    matches = list(result.matches)
    for i in range(5):
        matches[i] = cv2.DMatch(i, (i + 17) % 50, 0.0)
    corrupted = MatchResult("a", "b", tuple(matches), result.raw, result.matcher, result.ratio)

    homography = estimate_homography(features_a, features_b, corrupted, DEFAULT_HOMOGRAPHY)

    assert homography.n_inliers == 45
    assert 0.85 < homography.inlier_ratio < 0.95


def test_warp_canvas_fits_both_images():
    image_a = np.zeros((100, 80, 3), np.uint8)
    image_b = np.zeros((100, 80, 3), np.uint8)
    translation = np.array([[1.0, 0.0, 50.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    warp = warp_pair(image_a, image_b, translation)

    assert warp.size == (130, 100)
    assert warp.preview.shape[:2] == (100, 130)
    assert warp.overlap_pixels > 0


def test_outline_keeps_the_size_of_the_image_it_is_drawn_on():
    image_a = np.zeros((90, 120, 3), np.uint8)
    image_b = np.zeros((150, 200, 3), np.uint8)

    outline = outline_inside(image_b, image_a, np.eye(3))

    assert outline.shape == image_b.shape
    assert outline.sum() > 0          # the border was actually drawn


def test_corners_are_returned_in_the_right_order():
    image = np.zeros((60, 100, 3), np.uint8)

    corners = corners_of(image).reshape(-1, 2)

    assert corners.tolist() == [[0.0, 0.0], [100.0, 0.0], [100.0, 60.0], [0.0, 60.0]]
