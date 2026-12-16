"""SIFT feature detection and description (Phase 02).

What this module does
---------------------
* Wraps ``cv2.SIFT_create()`` in a small class driven by ``config.SIFTParams``.
* ``detect`` returns both halves of the result: the keypoints (where) and the
  descriptors (what the neighbourhood looks like, 128 floats per keypoint).
* Runs over any number of images at once and reports how many keypoints each
  one produced.
* Has the two experiments the phase asks for: changing ``nfeatures``, and
  testing the detector on views that differ in lighting and in size.

Run directly for a full Phase 02 report:

    python feature_detector.py
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

import config
from image_loader import load_images
from preprocessing import ProcessedImage, preprocess_records


# --------------------------------------------------------------------------
# Result objects
# --------------------------------------------------------------------------
@dataclass
class FeatureSet:
    """Everything SIFT produced for one image."""

    name: str
    keypoints: Tuple[cv2.KeyPoint, ...]
    descriptors: Optional[np.ndarray]
    image_shape: Tuple[int, int]          # (height, width) of the analysed image
    params: config.SIFTParams = config.DEFAULT_SIFT
    elapsed_ms: float = 0.0

    @property
    def n_keypoints(self) -> int:
        return len(self.keypoints)

    @property
    def descriptor_shape(self) -> Tuple[int, int]:
        if self.descriptors is None:
            return (0, 0)
        return tuple(self.descriptors.shape)  # type: ignore[return-value]

    def as_row(self) -> Dict[str, object]:
        rows, cols = self.descriptor_shape
        return {
            "image": self.name,
            "keypoints": self.n_keypoints,
            "descriptors": f"{rows} x {cols}",
            "dtype": "none" if self.descriptors is None else str(self.descriptors.dtype),
            "image_size": f"{self.image_shape[1]}x{self.image_shape[0]}",
            "time_ms": round(self.elapsed_ms, 1),
        }


# --------------------------------------------------------------------------
# Detector
# --------------------------------------------------------------------------
class SIFTDetector:
    """Thin, reusable wrapper around OpenCV's SIFT implementation."""

    def __init__(self, params: config.SIFTParams = config.DEFAULT_SIFT) -> None:
        self.params = params
        self.sift = cv2.SIFT_create(
            nfeatures=params.nfeatures,
            nOctaveLayers=params.n_octave_layers,
            contrastThreshold=params.contrast_threshold,
            edgeThreshold=params.edge_threshold,
            sigma=params.sigma,
        )

    # -- core -------------------------------------------------------------
    def detect(self, image: np.ndarray, name: str = "image") -> FeatureSet:
        """Detect keypoints and compute their descriptors for one image."""
        prepared = _as_grayscale_uint8(image)

        timer = cv2.getTickCount()
        keypoints, descriptors = self.sift.detectAndCompute(prepared, None)
        elapsed_ms = (cv2.getTickCount() - timer) / cv2.getTickFrequency() * 1000.0

        # OpenCV returns keypoints in detection order; sorting by response makes
        # the output stable and makes the nfeatures cap predictable.
        # Sort ONE list of indices and apply it to both outputs, so that
        # descriptors[i] always describes keypoints[i].
        order = sorted(range(len(keypoints)), key=lambda i: keypoints[i].response, reverse=True)
        keypoints = tuple(keypoints[i] for i in order)
        if descriptors is not None:
            descriptors = descriptors[order]

        return FeatureSet(
            name=name,
            keypoints=keypoints,
            descriptors=descriptors,
            image_shape=tuple(prepared.shape[:2]),  # type: ignore[arg-type]
            params=self.params,
            elapsed_ms=elapsed_ms,
        )

    # -- helpers ----------------------------------------------------------
    def with_nfeatures(self, nfeatures: int) -> "SIFTDetector":
        """Same detector, different keypoint budget (used by the experiment)."""
        params = config.SIFTParams(
            nfeatures=nfeatures,
            n_octave_layers=self.params.n_octave_layers,
            contrast_threshold=self.params.contrast_threshold,
            edge_threshold=self.params.edge_threshold,
            sigma=self.params.sigma,
        )
        return SIFTDetector(params)

    def describe(self) -> str:
        p = self.params
        return (
            f"SIFT(nfeatures={p.nfeatures}, nOctaveLayers={p.n_octave_layers}, "
            f"contrastThreshold={p.contrast_threshold}, edgeThreshold={p.edge_threshold}, "
            f"sigma={p.sigma})"
        )


def _as_grayscale_uint8(image: np.ndarray) -> np.ndarray:
    """SIFT needs a single-channel uint8 image; fix anything else quietly."""
    if image is None:
        raise ValueError("image is None")
    work = image
    if work.ndim == 3:
        if work.shape[2] == 4:
            work = cv2.cvtColor(work, cv2.COLOR_BGRA2GRAY)
        else:
            work = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    if work.dtype != np.uint8:
        work = np.clip(work, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(work)


# --------------------------------------------------------------------------
# Batch helpers - work for any number of images
# --------------------------------------------------------------------------
def extract_features(
    images: Mapping[str, np.ndarray],
    detector: Optional[SIFTDetector] = None,
) -> Dict[str, FeatureSet]:
    """Run the detector over ``{name: image}`` and return ``{name: FeatureSet}``."""
    detector = detector or SIFTDetector()
    return {name: detector.detect(image, name=name) for name, image in images.items()}


def extract_from_processed(
    processed: Mapping[str, ProcessedImage],
    detector: Optional[SIFTDetector] = None,
) -> Dict[str, FeatureSet]:
    """Same as ``extract_features`` but for Phase 01 ``ProcessedImage`` objects."""
    return extract_features({name: item.image for name, item in processed.items()}, detector)


def keypoint_table(feature_sets: Mapping[str, FeatureSet]) -> List[Dict[str, object]]:
    """Rows ready for printing or for a pandas DataFrame."""
    return [fs.as_row() for fs in feature_sets.values()]


def print_keypoint_counts(feature_sets: Mapping[str, FeatureSet]) -> None:
    """One line per image: the number the phase asks us to record."""
    total = 0
    for name, fs in feature_sets.items():
        print(f"{name:<28} -> {fs.n_keypoints:>6} keypoints | descriptors {fs.descriptor_shape[0]}x{fs.descriptor_shape[1]}")
        total += fs.n_keypoints
    if feature_sets:
        average = total / len(feature_sets)
        print("-" * 72)
        print(f"{len(feature_sets)} image(s), {total} keypoints total, {average:.1f} on average")


def save_descriptors(feature_set: FeatureSet, out_dir: Path | str = config.FEATURE_DIR) -> Path:
    """Save the descriptor matrix (N x 128 float32) next to a small text note."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(feature_set.name).stem
    array_path = out_dir / f"{stem}_descriptors.npy"
    np.save(array_path, feature_set.descriptors if feature_set.descriptors is not None else np.empty((0, 128), np.float32))

    meta_path = out_dir / f"{stem}_keypoints.csv"
    lines = ["x,y,size,angle,response,octave,class_id"]
    for kp in feature_set.keypoints:
        lines.append(
            f"{kp.pt[0]:.2f},{kp.pt[1]:.2f},{kp.size:.2f},{kp.angle:.2f},"
            f"{kp.response:.5f},{kp.octave},{kp.class_id}"
        )
    meta_path.write_text("\n".join(lines), encoding="utf-8")
    return array_path


# --------------------------------------------------------------------------
# Experiment 1: change nfeatures
# --------------------------------------------------------------------------
def run_nfeatures_experiment(
    image: np.ndarray,
    name: str = "image",
    values: Sequence[int] = config.NFEATURES_GRID,
    base_params: config.SIFTParams = config.DEFAULT_SIFT,
) -> List[Dict[str, object]]:
    """Detect the same image with different ``nfeatures`` caps.

    ``nfeatures=0`` means "keep every keypoint SIFT finds", so it is the
    reference point for the others.
    """
    rows: List[Dict[str, object]] = []
    for value in values:
        params = config.SIFTParams(
            nfeatures=value,
            n_octave_layers=base_params.n_octave_layers,
            contrast_threshold=base_params.contrast_threshold,
            edge_threshold=base_params.edge_threshold,
            sigma=base_params.sigma,
        )
        detector = SIFTDetector(params)
        fs = detector.detect(image, name=f"{name} (nfeatures={value})")
        rows.append(
            {
                "nfeatures": value,
                "keypoints": fs.n_keypoints,
                "descriptor_shape": fs.descriptor_shape,
                "time_ms": round(fs.elapsed_ms, 1),
            }
        )
    return rows


# --------------------------------------------------------------------------
# Experiment 2: robustness to lighting and size
# --------------------------------------------------------------------------
def run_robustness_check(
    images: Mapping[str, np.ndarray],
    baseline_name: str,
    detector: Optional[SIFTDetector] = None,
) -> List[Dict[str, object]]:
    """Detect on each variant and compare the keypoint count to the baseline."""
    detector = detector or SIFTDetector()
    results = extract_features(images, detector)
    baseline = results.get(baseline_name)
    baseline_count = baseline.n_keypoints if baseline else 0

    rows: List[Dict[str, object]] = []
    for name, fs in results.items():
        ratio = (fs.n_keypoints / baseline_count * 100.0) if baseline_count else 0.0
        rows.append(
            {
                "variant": name,
                "keypoints": fs.n_keypoints,
                "image_size": f"{fs.image_shape[1]}x{fs.image_shape[0]}",
                "vs_baseline_%": round(ratio, 1),
            }
        )
    return rows


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="SIFT detection over a folder of images.")
    parser.add_argument("--input-dir", default=str(config.INPUT_DIR))
    parser.add_argument("--save", action="store_true", help="write descriptors to outputs/features")
    args = parser.parse_args()

    config.ensure_directories()
    records = load_images(args.input_dir)
    processed = preprocess_records(records)

    detector = SIFTDetector()
    print(detector.describe())
    print(f"\nImages: {len(processed)}")
    feature_sets = extract_from_processed(processed, detector)

    print(f"\n{'image':<28}{'keypoints':>10}{'descriptors':>16}{'size':>12}{'ms':>8}")
    print("-" * 74)
    for fs in feature_sets.values():
        row = fs.as_row()
        print(
            f"{row['image'][:27]:<28}{row['keypoints']:>10}{row['descriptors']:>16}"
            f"{row['image_size']:>12}{row['time_ms']:>8}"
        )
    print("-" * 74)
    total = sum(fs.n_keypoints for fs in feature_sets.values())
    print(f"{len(feature_sets)} image(s), {total} keypoints total")

    if args.save:
        for fs in feature_sets.values():
            print(f"saved {save_descriptors(fs)}")


if __name__ == "__main__":
    main()
