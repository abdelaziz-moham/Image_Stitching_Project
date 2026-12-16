"""Tests for Phase 03 - feature matching.

Run with:

    python -m pytest tests -q

The matching tests build a small synthetic scene and cut two overlapping views
out of it, so they need no image files and run in about a second.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from feature_detector import SIFTDetector  # noqa: E402
from feature_matcher import (  # noqa: E402
    DEFAULT_MATCH,
    build_matcher,
    cap_keypoints,
    match_pair,
    pair_descriptors,
    rank_pairs,
)
from preprocessing import preprocess_image  # noqa: E402


def synthetic_scene(seed: int = 3, size: tuple = (300, 520)) -> np.ndarray:
    """A textured image - rectangles and circles - so SIFT finds real corners."""
    rng = np.random.default_rng(seed)
    height, width = size
    scene = np.full((height, width, 3), 235, np.uint8)
    for _ in range(90):
        p1 = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        p2 = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        colour = tuple(int(c) for c in rng.integers(0, 255, 3))
        scene = cv2.rectangle(scene, p1, p2, colour, int(rng.integers(1, 3)))
    for _ in range(40):
        centre = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        colour = tuple(int(c) for c in rng.integers(0, 255, 3))
        scene = cv2.circle(scene, centre, int(rng.integers(6, 22)), colour, -1)
    return scene


def two_views() -> dict:
    """Two overlapping crops of the same scene, pre-processed and matched."""
    scene = synthetic_scene()
    views = {"a.jpg": scene[:, :380], "b.jpg": scene[:, 140:]}

    processed = {name: preprocess_image(image, name=name) for name, image in views.items()}
    detector = SIFTDetector()
    features = {name: detector.detect(item.image, name=name) for name, item in processed.items()}
    paired = {name: pair_descriptors(fs, processed[name].image) for name, fs in features.items()}
    capped = {name: cap_keypoints(fs, DEFAULT_MATCH.max_features) for name, fs in paired.items()}
    return {"processed": processed, "features": capped}


def test_pair_descriptors_keeps_keypoints_and_descriptor_rows_aligned():
    scene = synthetic_scene()
    processed = preprocess_image(scene, name="scene")
    features = SIFTDetector().detect(processed.image, name="scene")

    paired = pair_descriptors(features, processed.image)

    assert paired.descriptors is not None
    assert len(paired.keypoints) == paired.descriptors.shape[0]


def test_cap_keypoints_keeps_only_the_requested_number():
    scene = synthetic_scene()
    processed = preprocess_image(scene, name="scene")
    features = SIFTDetector().detect(processed.image, name="scene")

    capped = cap_keypoints(features, max_features=200)

    assert capped.n_keypoints == 200
    assert capped.descriptors.shape[0] == 200
    # The strongest are kept, and the detector already sorts by response.
    assert capped.keypoints[0].response >= capped.keypoints[-1].response


def test_two_overlapping_views_produce_matches():
    state = two_views()
    result = match_pair(state["features"]["a.jpg"], state["features"]["b.jpg"], DEFAULT_MATCH)

    assert result.raw > 0
    assert result.n_good > 50
    assert result.n_good <= result.raw


def test_overlapping_pair_scores_above_a_non_overlapping_one():
    state = two_views()
    features = dict(state["features"])
    blank = preprocess_image(np.full((300, 300, 3), 255, np.uint8), name="blank.jpg")
    blank_features = SIFTDetector().detect(blank.image, name="blank.jpg")
    features["blank.jpg"] = cap_keypoints(pair_descriptors(blank_features, blank.image))

    scores = rank_pairs(features, DEFAULT_MATCH)
    best = scores[0]

    assert {best.name_a, best.name_b} == {"a.jpg", "b.jpg"}
    assert best.inliers > 0


def test_match_pair_returns_nothing_for_empty_descriptors():
    state = two_views()
    features = state["features"]["a.jpg"]
    empty = cap_keypoints(features, max_features=0)
    empty.descriptors = np.empty((0, 128), np.float32)
    empty.keypoints = ()

    result = match_pair(features, empty, DEFAULT_MATCH)

    assert result.n_good == 0
    assert result.raw == 0


def test_both_matchers_are_accepted_and_anything_else_is_not():
    assert build_matcher(DEFAULT_MATCH) is not None
    bad = type(DEFAULT_MATCH)(matcher="orb")
    try:
        build_matcher(bad)
    except ValueError:
        pass
    else:  # pragma: no cover - only runs if the guard is missing
        raise AssertionError("an unknown matcher name should raise ValueError")
