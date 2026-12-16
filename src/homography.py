"""Homography estimation between two matched images (Phase 04).

What this module does
---------------------
* Fits the 3x3 homography that maps image A onto image B from the Phase 03
  matches, with RANSAC throwing away the wrong ones.
* Reports the quality numbers the phase asks for: inlier count and ratio, mean
  reprojection error, RMSE, and how much of image A the inliers actually span.
* Rejects degenerate transforms (too few inliers, extreme scale change, extreme
  perspective) instead of handing back a matrix that only looks fine.

Warping an image with the matrix is a separate job and lives in
``image_warper.py``, so this module only estimates and reports.

Run directly for a full Phase 04 report:

    python homography.py
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import cv2
import numpy as np
import matplotlib.pyplot as plt

import config
from feature_matcher import (
    DEFAULT_MATCH,
    MatchParams,
    MatchResult,
    match_pair,
    match_points,
    prepare_features,
    rank_pairs,
)

# --------------------------------------------------------------------------
# Output folders
# --------------------------------------------------------------------------
RANSAC_FIGURE: Path = config.FIGURE_DIR / "ransac_experiment.png"
PAIR_CSV: Path = config.PAIR_CSV

# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class HomographyParams:
    """Limits for the homography stage.

    ransac_threshold : pixels; a match agreeing with H within this is an inlier.
    threshold_grid : values swept in the experiment.
    min_good_matches : fewer matches than this and RANSAC is not attempted.
    min_inliers : fewer inliers than this and the matrix is rejected.
    """

    ransac_threshold: float = DEFAULT_MATCH.ransac_threshold
    threshold_grid: Tuple[float, ...] = (3.0, 5.0, 10.0)
    min_good_matches: int = DEFAULT_MATCH.min_good_matches
    min_inliers: int = DEFAULT_MATCH.min_inliers

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


DEFAULT_HOMOGRAPHY: HomographyParams = HomographyParams()

# --------------------------------------------------------------------------
# Result objects
# --------------------------------------------------------------------------
@dataclass
class HomographyResult:
    """One RANSAC run: the matrix, its mask and the quality numbers."""

    name_a: str
    name_b: str
    matrix: Optional[np.ndarray]
    mask: Optional[np.ndarray]
    n_matches: int
    n_inliers: int = 0
    inlier_ratio: float = 0.0
    mean_error_px: float = float("inf")
    rmse_px: float = float("inf")
    coverage: Optional[float] = None
    success: bool = False
    reason: str = ""

    # -- convenience ------------------------------------------------------
    @property
    def n_outliers(self) -> int:
        return self.n_matches - self.n_inliers

    def as_row(self) -> Dict[str, object]:
        return {
            "pair": f"{self.name_a} -> {self.name_b}",
            "good_matches": self.n_matches,
            "inliers": self.n_inliers,
            "inlier_ratio": round(self.inlier_ratio, 3),
            "mean_error_px": round(self.mean_error_px, 3),
            "rmse_px": round(self.rmse_px, 3),
            "coverage": "n/a" if self.coverage is None else round(self.coverage, 3),
            "homography_ok": self.success,
            "reason": self.reason,
        }


@dataclass
class WarpResult:
    """The two images mapped onto one canvas, plus what is where on it."""

    preview: np.ndarray          # A and B combined, overlap averaged 50/50
    warped_a: np.ndarray
    warped_b: np.ndarray
    mask_a: np.ndarray
    mask_b: np.ndarray
    translation: np.ndarray      # T, applied so no coordinate is negative
    size: Tuple[int, int]        # (width, height) of the canvas

    @property
    def overlap_pixels(self) -> int:
        return int((self.mask_a & self.mask_b).sum())

# --------------------------------------------------------------------------
# Homography
# --------------------------------------------------------------------------
def estimate_homography(
    features_a,
    features_b,
    result: MatchResult,
    params: HomographyParams = DEFAULT_HOMOGRAPHY,
    image_shape: Optional[Tuple[int, int]] = None,
) -> HomographyResult:
    """Estimate H (A -> B) with RANSAC and measure how much to trust it."""
    out = HomographyResult(result.name_a, result.name_b, None, None, result.n_good)

    if result.n_good < params.min_good_matches:
        out.reason = f"only {result.n_good} matches (need {params.min_good_matches})"
        return out

    pts_a, pts_b = match_points(features_a, features_b, result)
    matrix, mask = cv2.findHomography(
        pts_a, pts_b, cv2.RANSAC, params.ransac_threshold,
        maxIters=2000, confidence=0.995,
    )
    if matrix is None or mask is None:
        out.reason = "findHomography failed"
        return out

    mask = mask.ravel().astype(bool)
    projected = cv2.perspectiveTransform(pts_a, matrix)
    errors = np.linalg.norm(projected - pts_b, axis=2).ravel()
    inlier_errors = errors[mask] if mask.any() else np.array([np.inf])

    out.matrix = matrix
    out.mask = mask
    out.n_inliers = int(mask.sum())
    out.inlier_ratio = out.n_inliers / result.n_good if result.n_good else 0.0
    out.mean_error_px = float(inlier_errors.mean())
    out.rmse_px = float(np.sqrt((inlier_errors ** 2).mean()))

    # Coverage: how much of image A the inliers span. Inliers squeezed into a
    # small area (or lying on a line) give a shaky matrix even when the error
    # looks small, so it is worth reporting next to the error.
    if image_shape is not None and out.n_inliers >= 4:
        xs, ys = pts_a[mask, 0, 0], pts_a[mask, 0, 1]
        area = (xs.max() - xs.min()) * (ys.max() - ys.min())
        out.coverage = float(area / (image_shape[0] * image_shape[1]))

    # Sanity checks - a matrix that passes these is still not guaranteed
    # correct, but one that fails them is certainly wrong.
    normalised = matrix / matrix[2, 2] if abs(matrix[2, 2]) > 1e-12 else None
    if out.n_inliers < params.min_inliers:
        out.reason = f"only {out.n_inliers} inliers (need {params.min_inliers})"
    elif normalised is None or not np.all(np.isfinite(normalised)):
        out.reason = "invalid matrix"
    elif not (0.05 < abs(np.linalg.det(normalised[:2, :2])) < 20):
        out.reason = "extreme scale change"
    elif abs(normalised[2, 0]) > 1e-2 or abs(normalised[2, 1]) > 1e-2:
        out.reason = "extreme perspective"
    else:
        out.success = True
    return out


def run_threshold_experiment(
    features_a,
    features_b,
    result: MatchResult,
    params: HomographyParams = DEFAULT_HOMOGRAPHY,
    save_figure: bool = False,
) -> List[Dict[str, object]]:
    """Same matches, different RANSAC thresholds: strict against lenient."""
    rows: List[Dict[str, object]] = []
    results: List[HomographyResult] = []
    for value in params.threshold_grid:
        variant = HomographyParams(
            ransac_threshold=value,
            threshold_grid=params.threshold_grid,
            min_good_matches=params.min_good_matches,
            min_inliers=params.min_inliers,
        )
        run = estimate_homography(features_a, features_b, result, variant)
        results.append(run)
        rows.append({"threshold": value, **run.as_row()})

    if save_figure:
        figure, axes = plt.subplots(figsize=(6, 3.2))
        axes.bar([str(value) for value in params.threshold_grid],
                 [run.n_inliers for run in results], color=config.BAR_COLOR)
        axes.set_xlabel("RANSAC threshold (px)")
        axes.set_ylabel("inliers")
        axes.set_title("Effect of the RANSAC threshold")
        figure.tight_layout()
        RANSAC_FIGURE.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(RANSAC_FIGURE, dpi=config.FIGURE_DPI, bbox_inches="tight")
        plt.close(figure)
    return rows

# --------------------------------------------------------------------------
# Saving and printing
# --------------------------------------------------------------------------
def write_pair_csv(row: Mapping[str, object]) -> Path:
    """One row: the numbers for the pair that was tested."""
    PAIR_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(PAIR_CSV, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
    return PAIR_CSV


def print_homography(result: HomographyResult) -> None:
    """The Phase 04 quality report for one pair."""
    print(f"pair          : {result.name_a} -> {result.name_b}")
    print(f"good matches  : {result.n_matches}")
    print(f"inliers       : {result.n_inliers} ({100.0 * result.inlier_ratio:.1f}%)")
    print(f"outliers      : {result.n_outliers}")
    print(f"reproj. error : mean {result.mean_error_px:.3f} px, RMSE {result.rmse_px:.3f} px")
    if result.coverage is not None:
        print(f"inlier spread : {100.0 * result.coverage:.0f}% of image A")
        if result.coverage < 0.05:
            print("WARNING: the inliers cover a tiny area - the homography may be unreliable.")
    print(f"accepted      : {result.success}" + (f" ({result.reason})" if result.reason else ""))
    print("H =")
    print(np.round(result.matrix, 5) if result.matrix is not None else None)

# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate the homography between two images (Phase 04).")
    parser.add_argument("--input-dir", default=str(config.INPUT_DIR))
    parser.add_argument("--image-a", default="", help="name of image A (default: best overlapping pair)")
    parser.add_argument("--image-b", default="", help="name of image B")
    parser.add_argument("--ransac", type=float, default=DEFAULT_HOMOGRAPHY.ransac_threshold)
    parser.add_argument("--save", action="store_true", help="write the warped images to outputs/alignment")
    args = parser.parse_args()

    config.ensure_directories()
    params = HomographyParams(ransac_threshold=args.ransac)
    match_params = MatchParams(ransac_threshold=args.ransac)

    records, processed, features = prepare_features(args.input_dir, match_params)
    print(f"{len(processed)} image(s) prepared from {Path(args.input_dir)}")
    if len(features) < 2:
        print("Need at least 2 usable images to estimate a homography.")
        return

    scores = rank_pairs(features, match_params)
    if args.image_a and args.image_b:
        name_a, name_b = args.image_a, args.image_b
    else:
        name_a, name_b = scores[0].name_a, scores[0].name_b
    print(f"best pair     : {name_a} -> {name_b}")

    result = match_pair(features[name_a], features[name_b], match_params)
    homography = estimate_homography(
        features[name_a], features[name_b], result, params,
        image_shape=processed[name_a].shape,
    )
    print()
    print_homography(homography)

    threshold_rows = run_threshold_experiment(
        features[name_a], features[name_b], result, params, save_figure=True,
    )
    print()
    print(f"{'threshold':<12}{'inliers':>9}{'ratio':>9}{'mean err':>11}{'ok':>6}")
    print("-" * 47)
    for row in threshold_rows:
        print(f"{row['threshold']:<12.1f}{row['inliers']:>9}{row['inlier_ratio']:>9.3f}"
              f"{row['mean_error_px']:>11.3f}{str(row['homography_ok']):>6}")
    print(f"\nthreshold chart: {RANSAC_FIGURE}")

    if not homography.success:
        print(f"\nThe homography was rejected ({homography.reason}).")

    print(f"\nsummary : {write_pair_csv(homography.as_row())}")


if __name__ == "__main__":
    main()
