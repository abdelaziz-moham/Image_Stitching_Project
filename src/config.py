"""Central configuration for the image-stitching (panorama) project.

Phase 01 - Environment & Data Preparation
Phase 02 - Feature Detection (SIFT)
Phase 03 - Feature Matching
Phase 04 - Homography Estimation

Everything that another module might want to change lives here: paths,
image pre-processing settings, the SIFT parameters and the matching /
homography limits. Every path is built from the location of this file, so
the project runs from any folder and on any machine.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Tuple

# --------------------------------------------------------------------------
# Project identity
# --------------------------------------------------------------------------
PROJECT_NAME = "Image Stitching / Panorama Reconstruction"
PROJECT_PHASE = "Phase 01 - 04"
AUTHOR = "Abdallah Ahmed"
ACADEMIC_NUMBER = "20240326"

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent

DATA_DIR: Path = BASE_DIR / "data"
INPUT_DIR: Path = DATA_DIR / "input"          # any number of overlapping images
ROBUSTNESS_DIR: Path = DATA_DIR / "robustness"  # same scene: bright / dark / small
INVALID_DIR: Path = DATA_DIR / "invalid"      # corrupt files, used to test validation

OUTPUT_DIR: Path = BASE_DIR / "outputs"
GRAYSCALE_DIR: Path = OUTPUT_DIR / "grayscale"
KEYPOINT_DIR: Path = OUTPUT_DIR / "keypoints"
FEATURE_DIR: Path = OUTPUT_DIR / "features"
FIGURE_DIR: Path = OUTPUT_DIR / "figures"
SUMMARY_CSV: Path = OUTPUT_DIR / "keypoint_summary.csv"

# Phase 03 / 04 outputs
MATCH_DIR: Path = OUTPUT_DIR / "matches"
WARP_DIR: Path = OUTPUT_DIR / "alignment"
MATCHING_CSV: Path = OUTPUT_DIR / "matching_stats.csv"
PAIR_CSV: Path = OUTPUT_DIR / "pair_summary.csv"
PAIR_TABLE_CSV: Path = OUTPUT_DIR / "pair_table.csv"

# Directories that must exist before the pipeline runs.
REQUIRED_DIRS: Tuple[Path, ...] = (
    INPUT_DIR,
    ROBUSTNESS_DIR,
    INVALID_DIR,
    OUTPUT_DIR,
    GRAYSCALE_DIR,
    KEYPOINT_DIR,
    FEATURE_DIR,
    FIGURE_DIR,
)

# --------------------------------------------------------------------------
# Image loading / validation
# --------------------------------------------------------------------------
IMAGE_EXTENSIONS: Tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
)

# An image smaller than this on either side is rejected as unusable for SIFT.
MIN_IMAGE_SIDE: int = 64

# --------------------------------------------------------------------------
# Pre-processing (Phase 01)
# --------------------------------------------------------------------------
# Images wider than this are down-scaled before feature detection.
MAX_WIDTH: int = 1280
CONVERT_TO_GRAYSCALE: bool = True
USE_CLAHE: bool = False            # contrast equalisation, off by default
CLAHE_CLIP_LIMIT: float = 2.0
CLAHE_TILE_GRID: Tuple[int, int] = (8, 8)
JPEG_QUALITY: int = 95

# --------------------------------------------------------------------------
# SIFT parameters (Phase 02)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class SIFTParams:
    """Parameters passed straight to cv2.SIFT_create().

    nfeatures         : maximum number of keypoints kept (0 = keep them all).
    n_octave_layers   : scales per octave in the Gaussian pyramid.
    contrast_threshold: minimum contrast; higher = fewer, stronger keypoints.
    edge_threshold    : rejects keypoints sitting on a single edge.
    sigma             : blur applied to the first octave.
    """

    nfeatures: int = 0
    n_octave_layers: int = 3
    contrast_threshold: float = 0.04
    edge_threshold: float = 10.0
    sigma: float = 1.6

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


# Default detector used by every module.
DEFAULT_SIFT: SIFTParams = SIFTParams()

# Values tested in the "change nfeatures" experiment (Phase 02 task).
NFEATURES_GRID: Tuple[int, ...] = (0, 200, 500, 1000, 2000)

# --------------------------------------------------------------------------
# Visualisation
# --------------------------------------------------------------------------
FIGURE_DPI: int = 130
RICH_KEYPOINTS: bool = True        # draw size + orientation, not just a dot
POINT_COLOR: Tuple[int, int, int] = (0, 255, 0)   # BGR
BAR_COLOR: str = "#2a6fdb"
RANDOM_SEED: int = 42


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def ensure_directories(verbose: bool = False) -> Dict[str, Path]:
    """Create every folder the pipeline writes to.

    Returns a mapping of logical name -> path, so callers can log what was
    created without hard-coding the names again.
    """
    created: Dict[str, Path] = {}
    for directory in REQUIRED_DIRS:
        directory.mkdir(parents=True, exist_ok=True)
        created[directory.name] = directory
        if verbose:
            print(f"[config] ready: {directory}")
    return created


def describe() -> str:
    """Short human-readable summary of the active configuration."""
    sift = DEFAULT_SIFT
    lines = [
        f"{PROJECT_NAME} - {PROJECT_PHASE}",
        f"author          : {AUTHOR} ({ACADEMIC_NUMBER})",
        f"base dir        : {BASE_DIR}",
        f"input dir       : {INPUT_DIR}",
        f"output dir      : {OUTPUT_DIR}",
        f"max width       : {MAX_WIDTH} px",
        f"grayscale       : {CONVERT_TO_GRAYSCALE}",
        f"CLAHE           : {USE_CLAHE}",
        f"SIFT            : nfeatures={sift.nfeatures}, octave_layers={sift.n_octave_layers}, "
        f"contrast={sift.contrast_threshold}, edge={sift.edge_threshold}, sigma={sift.sigma}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    ensure_directories()
    print(describe())
