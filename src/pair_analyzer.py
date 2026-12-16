"""Pairwise feature matching for Phase 05 - Automatic Image Ordering.

This module consumes Phase 02 FeatureSet objects. It does not modify or
re-implement the team's feature detector, matcher, or homography modules.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Mapping, Optional

import cv2
import numpy as np


@dataclass
class PairMatchResult:
    image_a: str
    image_b: str
    good_matches: int = 0
    inliers: int = 0
    inlier_ratio: float = 0.0
    match_score: float = 0.0
    accepted: bool = False
    reason: str = ""
    homography: Optional[np.ndarray] = None

    def as_dict(self) -> dict:
        return {
            "image_a": self.image_a,
            "image_b": self.image_b,
            "good_matches": self.good_matches,
            "inliers": self.inliers,
            "inlier_ratio": self.inlier_ratio,
            "match_score": self.match_score,
            "accepted": self.accepted,
            "reason": self.reason,
        }


def _one_to_one(matches, keypoints_a, keypoints_b) -> list:
    """Keep only the closest match for every keypoint location in both images."""
    used_a, used_b, unique = set(), set(), []
    for match in sorted(matches, key=lambda m: m.distance):
        point_a = keypoints_a[match.queryIdx].pt
        point_b = keypoints_b[match.trainIdx].pt
        if point_a in used_a or point_b in used_b:
            continue
        used_a.add(point_a)
        used_b.add(point_b)
        unique.append(match)
    return unique


class PairAnalyzer:
    """Compare image feature sets using FLANN, Lowe's ratio test and RANSAC."""

    def __init__(
        self,
        ratio_threshold: float = 0.75,
        min_good_matches: int = 8,
        min_inliers: int = 8,
        min_inlier_ratio: float = 0.25,
        ransac_reproj_threshold: float = 4.0,
        flann_trees: int = 5,
        flann_checks: int = 50,
    ) -> None:
        if not 0 < ratio_threshold < 1:
            raise ValueError("ratio_threshold must be between 0 and 1")
        if min_good_matches < 4 or min_inliers < 4:
            raise ValueError("min_good_matches and min_inliers must be at least 4")
        self.ratio_threshold = ratio_threshold
        self.min_good_matches = min_good_matches
        self.min_inliers = min_inliers
        self.min_inlier_ratio = min_inlier_ratio
        self.ransac_reproj_threshold = ransac_reproj_threshold
        self.matcher = cv2.FlannBasedMatcher(
            dict(algorithm=1, trees=flann_trees), dict(checks=flann_checks)
        )

    def analyze_pair(self, features_a, features_b) -> PairMatchResult:
        """Return geometric match quality for two Phase 02 FeatureSet objects."""
        result = PairMatchResult(features_a.name, features_b.name)
        desc_a, desc_b = features_a.descriptors, features_b.descriptors
        if desc_a is None or desc_b is None or len(desc_a) < 2 or len(desc_b) < 2:
            result.reason = "insufficient_descriptors"
            return result

        # FLANN's KD-tree matcher expects float32 descriptors.
        desc_a = np.asarray(desc_a, dtype=np.float32)
        desc_b = np.asarray(desc_b, dtype=np.float32)
        try:
            pairs = self.matcher.knnMatch(desc_a, desc_b, k=2)
        except cv2.error:
            result.reason = "matching_failed"
            return result

        good = [m for pair in pairs if len(pair) == 2
                for m, n in [pair] if m.distance < self.ratio_threshold * n.distance]
        # One point may take part in only one match. Without this, many points
        # can match the same point and RANSAC "verifies" a collapsed homography.
        good = _one_to_one(good, features_a.keypoints, features_b.keypoints)
        result.good_matches = len(good)
        if len(good) < self.min_good_matches:
            result.reason = "not_enough_good_matches"
            return result

        points_a = np.float32([features_a.keypoints[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        points_b = np.float32([features_b.keypoints[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        try:
            homography, mask = cv2.findHomography(
                points_a, points_b, cv2.RANSAC, self.ransac_reproj_threshold
            )
        except cv2.error:
            homography, mask = None, None

        if homography is None or mask is None:
            result.reason = "homography_failed"
            return result

        inliers = int(mask.ravel().sum())
        ratio = inliers / len(good) if good else 0.0
        result.inliers = inliers
        result.inlier_ratio = float(ratio)
        result.homography = homography
        # The score rewards both a large inlier set and geometrically reliable matches.
        result.match_score = float(inliers * ratio)
        result.accepted = inliers >= self.min_inliers and ratio >= self.min_inlier_ratio
        result.reason = "overlap_detected" if result.accepted else "weak_geometric_overlap"
        return result

    def analyze_all_pairs(self, feature_sets: Mapping[str, object]) -> list[PairMatchResult]:
        """Analyze every unique pair once; input keys are image names."""
        results = []
        # Sorted names: each pair is always matched in the same direction
        # (image_a -> image_b), whatever order the images were supplied in.
        for name_a, name_b in combinations(sorted(feature_sets), 2):
            a, b = feature_sets[name_a], feature_sets[name_b]
            # Keep mapping keys as stable graph node names.
            if getattr(a, "name", name_a) != name_a or getattr(b, "name", name_b) != name_b:
                raise ValueError("FeatureSet.name must match its mapping key")
            results.append(self.analyze_pair(a, b))
        return results


def analyze_image_pairs(
    images: Mapping[str, np.ndarray], analyzer: Optional[PairAnalyzer] = None
) -> tuple[dict, list[PairMatchResult]]:
    """Convenience integration: extract Phase 02 SIFT features, then compare pairs.

    `images` must be {filename: BGR-or-grayscale ndarray}. The existing Phase 02
    detector is reused; no Phase 02 source file is changed.
    """
    from pathlib import Path
    import sys

    src_dir = str(Path(__file__).resolve().parent)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from feature_detector import extract_features

    feature_sets = extract_features(images)
    results = (analyzer or PairAnalyzer()).analyze_all_pairs(feature_sets)
    return feature_sets, results
