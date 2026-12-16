"""Feature matching between two images (Phase 03).

What this module does
---------------------
* Turns Phase 02 ``FeatureSet`` objects into match-ready keypoints: the
  descriptors are re-paired with the keypoints Phase 02 kept, then only the
  strongest ones are used (a real photo gives 10,000+ and most are weak).
* Matches the descriptors with FLANN or brute force and keeps only the winners
  of Lowe's ratio test.
* Scores every pair of images by its RANSAC inlier count, so the pair that
  really overlaps is found automatically instead of trusting file order.
* Draws the matches (inliers green, outliers red) and writes the statistics
  table used in the report.

Run directly for a full Phase 03 report:

    python feature_matcher.py
    python feature_matcher.py --matcher bf --ratio 0.75 --save
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

import config
from feature_detector import FeatureSet, SIFTDetector, extract_from_processed
from image_loader import ImageRecord, load_images
from preprocessing import ProcessedImage, preprocess_records, save_image

# --------------------------------------------------------------------------
# Output folders
# --------------------------------------------------------------------------
MATCH_DIR: Path = config.MATCH_DIR
RATIO_FIGURE: Path = config.FIGURE_DIR / "ratio_experiment.png"
MATCHING_CSV: Path = config.MATCHING_CSV

# Match lines: kept matches are green, RANSAC rejects are red (BGR).
GREEN: Tuple[int, int, int] = (0, 200, 0)
RED: Tuple[int, int, int] = (0, 0, 220)
BLUE: Tuple[int, int, int] = (255, 120, 0)

# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class MatchParams:
    """Settings for the matching stage, and the homography limits it needs.

    matcher : "flann" (approximate, fast on big sets) or "bf" (exact).
    ratio : Lowe's ratio test; a match is kept only when the best neighbour
        is clearly closer than the second best.
    max_features : strongest keypoints kept per image before matching.
    ratio_grid : ratio values swept in the experiment.
    ransac_threshold : pixels, used when a pair is scored and by Phase 04.
    min_good_matches : fewer matches than this and RANSAC is not attempted.
    min_inliers : fewer inliers than this and the homography is rejected.
    """

    matcher: str = "flann"
    ratio: float = 0.7
    flann_trees: int = 5
    flann_checks: int = 50
    max_features: int = 5000
    ratio_grid: Tuple[float, ...] = (0.6, 0.7, 0.8)
    ransac_threshold: float = 5.0
    min_good_matches: int = 10
    min_inliers: int = 8

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


DEFAULT_MATCH: MatchParams = MatchParams()

# --------------------------------------------------------------------------
# Result objects
# --------------------------------------------------------------------------
@dataclass
class MatchResult:
    """Everything one matching run produced for a pair of images."""

    name_a: str
    name_b: str
    matches: Tuple[cv2.DMatch, ...]
    raw: int                                  # neighbours returned by the matcher
    matcher: str
    ratio: float
    elapsed_ms: float = 0.0

    # -- convenience ------------------------------------------------------
    @property
    def n_good(self) -> int:
        return len(self.matches)

    @property
    def good_percent(self) -> float:
        return 100.0 * self.n_good / self.raw if self.raw else 0.0

    def as_row(self) -> Dict[str, object]:
        return {
            "pair": f"{self.name_a} -> {self.name_b}",
            "matcher": self.matcher,
            "ratio": self.ratio,
            "raw_matches": self.raw,
            "good_matches": self.n_good,
            "good_percent": round(self.good_percent, 1),
            "time_ms": round(self.elapsed_ms, 1),
        }


@dataclass
class PairScore:
    """How well two images overlap, judged by RANSAC before a full run."""

    name_a: str
    name_b: str
    good_matches: int
    inliers: int

    @property
    def ratio(self) -> float:
        return self.inliers / self.good_matches if self.good_matches else 0.0

    def as_row(self) -> Dict[str, object]:
        return {
            "image_a": self.name_a,
            "image_b": self.name_b,
            "good_matches": self.good_matches,
            "inliers": self.inliers,
            "inlier_ratio": round(self.ratio, 3),
        }

# --------------------------------------------------------------------------
# Colour images at the analysed size
# --------------------------------------------------------------------------
def color_images(
    records: Sequence[ImageRecord],
    processed: Mapping[str, ProcessedImage],
) -> Dict[str, np.ndarray]:
    """Colour versions of every image, resized exactly like the analysed one.

    Phase 01 kept grayscale only. SIFT keypoints live in the *resized*
    coordinate system, so anything drawn on them or warped later has to be
    resized the same way.
    """
    out: Dict[str, np.ndarray] = {}
    for record in records:
        item = processed.get(record.name)
        if item is None or record.image is None:
            continue
        image = record.image
        if item.scale != 1.0:
            height, width = item.shape
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        out[record.name] = image
    return out

# --------------------------------------------------------------------------
# Matcher
# --------------------------------------------------------------------------
def pair_descriptors(feature_set: FeatureSet, image: np.ndarray) -> FeatureSet:
    """Recompute the descriptors for the keypoints the ``FeatureSet`` holds.

    Phase 02 sorts its keypoints by SIFT response but keeps the descriptor
    matrix in detection order, so row i of ``descriptors`` no longer describes
    ``keypoints[i]``. Matching is built on exactly that pairing - ``queryIdx``
    is an index into both - so it is rebuilt here instead of trusted.

    ``cv2.SIFT.compute`` recomputes descriptors for keypoints that already
    exist, which is much cheaper than a second detection, and it returns the
    two in the same order. Phase 02 itself is left untouched.
    """
    keypoints = list(feature_set.keypoints)
    if not keypoints:
        return feature_set

    sift = cv2.SIFT_create(
        nfeatures=feature_set.params.nfeatures,
        nOctaveLayers=feature_set.params.n_octave_layers,
        contrastThreshold=feature_set.params.contrast_threshold,
        edgeThreshold=feature_set.params.edge_threshold,
        sigma=feature_set.params.sigma,
    )
    paired_keypoints, descriptors = sift.compute(_as_grayscale(image), keypoints)
    return FeatureSet(
        name=feature_set.name,
        keypoints=tuple(paired_keypoints),
        descriptors=descriptors,
        image_shape=feature_set.image_shape,
        params=feature_set.params,
        elapsed_ms=feature_set.elapsed_ms,
    )


def _as_grayscale(image: np.ndarray) -> np.ndarray:
    """SIFT works on one uint8 channel; anything else is converted quietly."""
    work = image
    if work.ndim == 3:
        work = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY if work.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)
    if work.dtype != np.uint8:
        work = np.clip(work, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(work)


def cap_keypoints(feature_set: FeatureSet, max_features: int = DEFAULT_MATCH.max_features) -> FeatureSet:
    """Keep the ``max_features`` strongest keypoints and their descriptors.

    The detector already sorts by SIFT response, so the strongest are first.
    """
    keypoints = feature_set.keypoints
    descriptors = feature_set.descriptors
    if max_features <= 0 or descriptors is None or len(keypoints) <= max_features:
        return feature_set
    return FeatureSet(
        name=feature_set.name,
        keypoints=keypoints[:max_features],
        descriptors=descriptors[:max_features],
        image_shape=feature_set.image_shape,
        params=feature_set.params,
        elapsed_ms=feature_set.elapsed_ms,
    )


def build_matcher(params: MatchParams = DEFAULT_MATCH) -> cv2.DescriptorMatcher:
    """FLANN (KD-tree) or brute force (L2) - both fit SIFT's float descriptors."""
    if params.matcher == "flann":
        return cv2.FlannBasedMatcher(
            dict(algorithm=1, trees=params.flann_trees),
            dict(checks=params.flann_checks),
        )
    if params.matcher == "bf":
        return cv2.BFMatcher(cv2.NORM_L2)
    raise ValueError(f"matcher must be 'flann' or 'bf', not {params.matcher!r}")


def match_pair(
    features_a: FeatureSet,
    features_b: FeatureSet,
    params: MatchParams = DEFAULT_MATCH,
) -> MatchResult:
    """Match two feature sets, keeping only the ratio-test winners.

    ``queryIdx`` points to a keypoint of A and ``trainIdx`` to one of B.
    """
    empty = MatchResult(features_a.name, features_b.name, (), 0, params.matcher, params.ratio)
    if features_a.descriptors is None or features_b.descriptors is None:
        return empty
    if len(features_a.descriptors) < 2 or len(features_b.descriptors) < 2:
        return empty

    matcher = build_matcher(params)
    timer = cv2.getTickCount()
    knn = matcher.knnMatch(
        features_a.descriptors.astype(np.float32),
        features_b.descriptors.astype(np.float32),
        k=2,
    )
    elapsed_ms = (cv2.getTickCount() - timer) / cv2.getTickFrequency() * 1000.0

    good: List[cv2.DMatch] = []
    for pair in knn:
        if len(pair) < 2:                 # FLANN can return fewer than 2 neighbours
            continue
        best, second = pair
        if best.distance < params.ratio * second.distance:
            good.append(best)

    good.sort(key=lambda m: m.distance)
    return MatchResult(
        name_a=features_a.name,
        name_b=features_b.name,
        matches=tuple(good),
        raw=len(knn),
        matcher=params.matcher,
        ratio=params.ratio,
        elapsed_ms=elapsed_ms,
    )

# --------------------------------------------------------------------------
# Choosing which pair to work on
# --------------------------------------------------------------------------
def pair_score(
    features_a: FeatureSet,
    features_b: FeatureSet,
    params: MatchParams = DEFAULT_MATCH,
) -> PairScore:
    """Good matches and RANSAC inliers for one pair - inliers are 0 on failure."""
    result = match_pair(features_a, features_b, params)
    score = PairScore(features_a.name, features_b.name, result.n_good, 0)
    if result.n_good < params.min_good_matches:
        return score

    pts_a, pts_b = match_points(features_a, features_b, result)
    _, mask = cv2.findHomography(pts_a, pts_b, cv2.RANSAC, params.ransac_threshold)
    score.inliers = 0 if mask is None else int(mask.sum())
    return score


def rank_pairs(
    feature_sets: Mapping[str, FeatureSet],
    params: MatchParams = DEFAULT_MATCH,
) -> List[PairScore]:
    """Score every pair of images, best overlap first."""
    names = list(feature_sets)
    scores: List[PairScore] = []
    for i, name_a in enumerate(names):
        for name_b in names[i + 1:]:
            scores.append(pair_score(feature_sets[name_a], feature_sets[name_b], params))
    scores.sort(key=lambda s: (s.inliers, s.good_matches), reverse=True)
    return scores


def match_points(
    features_a: FeatureSet,
    features_b: FeatureSet,
    result: MatchResult,
) -> Tuple[np.ndarray, np.ndarray]:
    """The matched keypoint positions as two (N, 1, 2) float32 arrays."""
    pts_a = np.float32([features_a.keypoints[m.queryIdx].pt for m in result.matches]).reshape(-1, 1, 2)
    pts_b = np.float32([features_b.keypoints[m.trainIdx].pt for m in result.matches]).reshape(-1, 1, 2)
    return pts_a, pts_b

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

    Green lines agree with the homography (or every line, before one is
    estimated); red lines were rejected by RANSAC.
    """
    height = max(image_a.shape[0], image_b.shape[0])
    canvas = np.zeros((height, image_a.shape[1] + image_b.shape[1], 3), np.uint8)
    canvas[: image_a.shape[0], : image_a.shape[1]] = image_a
    canvas[: image_b.shape[0], image_a.shape[1]:] = image_b
    offset = image_a.shape[1]

    ids = np.arange(len(result.matches))
    if len(ids) > max_draw:               # keep the picture readable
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


def save_matches(result: MatchResult, canvas: np.ndarray, name: str = "good_matches.png") -> Path:
    """Write a match picture into outputs/matches."""
    return save_image(MATCH_DIR / name, canvas)

# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------
def run_matcher_comparison(
    features_a: FeatureSet,
    features_b: FeatureSet,
    params: MatchParams = DEFAULT_MATCH,
) -> List[Dict[str, object]]:
    """Same pair and ratio, FLANN against brute force."""
    rows: List[Dict[str, object]] = []
    for name in ("flann", "bf"):
        variant = MatchParams(
            matcher=name,
            ratio=params.ratio,
            flann_trees=params.flann_trees,
            flann_checks=params.flann_checks,
            max_features=params.max_features,
            ratio_grid=params.ratio_grid,
            ransac_threshold=params.ransac_threshold,
            min_good_matches=params.min_good_matches,
            min_inliers=params.min_inliers,
        )
        rows.append(match_pair(features_a, features_b, variant).as_row())
    return rows


def run_ratio_experiment(
    features_a: FeatureSet,
    features_b: FeatureSet,
    params: MatchParams = DEFAULT_MATCH,
    save_figure: bool = False,
) -> List[Dict[str, object]]:
    """How many matches survive at different ratio thresholds."""
    import matplotlib.pyplot as plt

    rows: List[Dict[str, object]] = []
    for value in params.ratio_grid:
        variant = MatchParams(
            matcher=params.matcher,
            ratio=value,
            flann_trees=params.flann_trees,
            flann_checks=params.flann_checks,
            max_features=params.max_features,
            ratio_grid=params.ratio_grid,
            ransac_threshold=params.ransac_threshold,
            min_good_matches=params.min_good_matches,
            min_inliers=params.min_inliers,
        )
        rows.append(match_pair(features_a, features_b, variant).as_row())

    if save_figure:
        figure, axes = plt.subplots(figsize=(6, 3.2))
        axes.bar([str(r["ratio"]) for r in rows], [int(r["good_matches"]) for r in rows],
                 color=config.BAR_COLOR)
        axes.set_xlabel("ratio threshold")
        axes.set_ylabel("good matches")
        axes.set_title("Effect of the ratio test")
        figure.tight_layout()
        RATIO_FIGURE.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(RATIO_FIGURE, dpi=config.FIGURE_DPI, bbox_inches="tight")
        plt.close(figure)
    return rows


def write_matching_csv(rows: Sequence[Mapping[str, object]]) -> Path:
    """Write the matching statistics table."""
    import csv

    MATCHING_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(MATCHING_CSV, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return MATCHING_CSV

# --------------------------------------------------------------------------
# Printing helpers
# --------------------------------------------------------------------------
def print_pair_scores(scores: Sequence[PairScore], limit: int = 10) -> None:
    """Every pair, best overlap first - the phase wants this recorded."""
    print(f"{'image A':<28}{'image B':<28}{'good':>7}{'inliers':>9}")
    print("-" * 72)
    for score in scores[:limit]:
        print(f"{score.name_a[:27]:<28}{score.name_b[:27]:<28}"
              f"{score.good_matches:>7}{score.inliers:>9}")
    print("-" * 72)


def print_match_result(result: MatchResult) -> None:
    """The numbers the phase asks for, for the chosen pair."""
    row = result.as_row()
    print(f"pair          : {row['pair']}")
    print(f"matcher       : {row['matcher']} (ratio {row['ratio']})")
    print(f"raw matches   : {row['raw_matches']}")
    print(f"good matches  : {row['good_matches']} ({row['good_percent']}% kept)")
    print(f"time          : {row['time_ms']} ms")

# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def prepare_features(
    input_dir: Path | str = config.INPUT_DIR,
    params: MatchParams = DEFAULT_MATCH,
) -> Tuple[List[ImageRecord], Dict[str, ProcessedImage], Dict[str, FeatureSet]]:
    """Load, pre-process and detect, then cap the keypoints for matching."""
    records = load_images(input_dir)
    processed = preprocess_records(records)
    detected = extract_from_processed(processed, SIFTDetector())
    paired = {name: pair_descriptors(fs, processed[name].image) for name, fs in detected.items()}
    capped = {name: cap_keypoints(fs, params.max_features) for name, fs in paired.items()}
    return records, processed, capped


def main() -> None:
    parser = argparse.ArgumentParser(description="Match SIFT features between two images (Phase 03).")
    parser.add_argument("--input-dir", default=str(config.INPUT_DIR))
    parser.add_argument("--matcher", choices=("flann", "bf"), default=DEFAULT_MATCH.matcher)
    parser.add_argument("--ratio", type=float, default=DEFAULT_MATCH.ratio)
    parser.add_argument("--image-a", default="", help="name of image A (default: best overlapping pair)")
    parser.add_argument("--image-b", default="", help="name of image B")
    parser.add_argument("--save", action="store_true", help="write the match picture to outputs/matches")
    args = parser.parse_args()

    config.ensure_directories()
    params = MatchParams(matcher=args.matcher, ratio=args.ratio)

    records, processed, features = prepare_features(args.input_dir, params)
    print(f"{len(processed)} image(s) prepared from {Path(args.input_dir)}")
    if len(features) < 2:
        print("Need at least 2 usable images to match anything.")
        return

    scores = rank_pairs(features, params)
    print()
    print_pair_scores(scores)

    if args.image_a and args.image_b:
        name_a, name_b = args.image_a, args.image_b
    else:
        name_a, name_b = scores[0].name_a, scores[0].name_b
    print(f"best pair: {name_a} -> {name_b}")
    if scores[0].inliers < params.min_inliers:
        print("WARNING: even the best pair has very few inliers - do these photos overlap?")

    result = match_pair(features[name_a], features[name_b], params)
    print()
    print_match_result(result)

    comparison = run_matcher_comparison(features[name_a], features[name_b], params)
    print()
    print(f"{'matcher':<10}{'raw':>10}{'good':>10}{'ms':>10}")
    print("-" * 40)
    for row in comparison:
        print(f"{row['matcher']:<10}{row['raw_matches']:>10}{row['good_matches']:>10}{row['time_ms']:>10}")

    ratio_rows = run_ratio_experiment(features[name_a], features[name_b], params, save_figure=True)
    print()
    print(f"{'ratio':<10}{'raw':>10}{'good':>10}{'kept %':>10}")
    print("-" * 40)
    for row in ratio_rows:
        print(f"{row['ratio']:<10.2f}{row['raw_matches']:>10}{row['good_matches']:>10}{row['good_percent']:>10}")

    csv_path = write_matching_csv(comparison + ratio_rows)
    print(f"\nstatistics : {csv_path}")
    print(f"ratio chart: {RATIO_FIGURE}")

    if args.save:
        colors = color_images(records, processed)
        canvas = draw_matches(colors[name_a], features[name_a], colors[name_b], features[name_b], result)
        print(f"saved {save_matches(result, canvas)}")


if __name__ == "__main__":
    main()
