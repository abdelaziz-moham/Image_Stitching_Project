"""Drawing and saving the matches (Phase 03 and Phase 04).

Two pictures are produced here:

* the good matches between two images, one line per match, saved to
  ``outputs/matches/good_matches.png``;
* the same picture coloured by the homography - green lines agree with it,
  red ones were rejected by RANSAC - saved to ``outputs/matches/ransac_inliers.png``.

The drawing is kept out of ``feature_matcher`` and ``homography`` on purpose:
those two modules compute, this one shows.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Tuple

# Allow "python visualization/matches.py" as well as "from visualization import ...".
# config.py lives in src/, but the project root is added too, so the import works
# whether the project is run from the root or from inside src/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
for candidate in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import cv2
import numpy as np

import config
from feature_detector import FeatureSet
from feature_matcher import MatchResult
from preprocessing import save_image

# Kept matches are green, RANSAC rejects are red (BGR).
GREEN: Tuple[int, int, int] = (0, 200, 0)
RED: Tuple[int, int, int] = (0, 0, 220)

# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
def draw_matches(
    image_a: np.ndarray,
    features_a: FeatureSet,
    image_b: np.ndarray,
    features_b: FeatureSet,
    result: MatchResult,
    inlier_mask: Optional[np.ndarray] = None,
    max_draw: int = 150,
) -> np.ndarray:
    """Both images side by side, one line per match.

    ``inlier_mask`` comes from the homography: with a mask, the matches that
    agree with it are green and the rejected ones are red. Without one, every
    line is green. The lines are thinned to ``max_draw`` so the picture stays
    readable.
    """
    height = max(image_a.shape[0], image_b.shape[0])
    canvas = np.zeros((height, image_a.shape[1] + image_b.shape[1], 3), np.uint8)
    canvas[: image_a.shape[0], : image_a.shape[1]] = image_a
    canvas[: image_b.shape[0], image_a.shape[1]:] = image_b
    offset = image_a.shape[1]

    ids = np.arange(len(result.matches))
    if len(ids) > max_draw:
        ids = np.linspace(0, len(result.matches) - 1, max_draw).astype(int)

    for i in ids:
        match = result.matches[i]
        p1 = tuple(int(v) for v in features_a.keypoints[match.queryIdx].pt)
        p2 = (int(features_b.keypoints[match.trainIdx].pt[0]) + offset,
              int(features_b.keypoints[match.trainIdx].pt[1]))
        keep = inlier_mask is None or bool(inlier_mask[i])
        color = GREEN if keep else RED
        cv2.line(canvas, p1, p2, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, p1, 3, color, -1)
        cv2.circle(canvas, p2, 3, color, -1)
    return canvas

# --------------------------------------------------------------------------
# Saving
# --------------------------------------------------------------------------
def save_matches(canvas: np.ndarray, name: str = "good_matches.png") -> Path:
    """Write the match picture into outputs/matches."""
    return save_image(config.MATCH_DIR / name, canvas)


def save_inliers(canvas: np.ndarray, name: str = "ransac_inliers.png") -> Path:
    """Write the inliers/outliers picture into outputs/matches."""
    return save_image(config.MATCH_DIR / name, canvas)
