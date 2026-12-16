"""Unit tests for Phase 05 graph construction and automatic ordering."""
import sys
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from image_graph import build_image_graph, get_connected_components
from image_ordering import order_images


def pair(a, b, score=10.0, accepted=True):
    return {
        "image_a": a, "image_b": b, "match_score": score,
        "good_matches": 20, "inliers": 15, "inlier_ratio": 0.75,
        "accepted": accepted,
    }


def test_build_graph_and_ignore_rejected_pairs():
    results = [pair("A", "B", 20), pair("B", "C", 18), pair("A", "D", 1, False)]
    graph = build_image_graph(results, image_names=["A", "B", "C", "D"])
    assert set(graph.nodes) == {"A", "B", "C", "D"}
    assert set(map(frozenset, graph.edges)) == {frozenset(("A", "B")), frozenset(("B", "C"))}
    assert graph.degree("D") == 0


def test_connected_components_are_detected():
    graph = nx.Graph()
    graph.add_edges_from([("A", "B"), ("B", "C"), ("X", "Y")])
    graph.add_node("Z")
    assert get_connected_components(graph) == [["A", "B", "C"], ["X", "Y"], ["Z"]]


def test_ordering_recovers_chain_even_with_random_input_order():
    graph = build_image_graph([
        pair("img_3", "img_4", 30),
        pair("img_1", "img_2", 40),
        pair("img_2", "img_3", 35),
    ], image_names=["img_3", "img_1", "img_4", "img_2"])
    result = order_images(graph)
    assert result.best_order in (
        ["img_1", "img_2", "img_3", "img_4"],
        ["img_4", "img_3", "img_2", "img_1"],
    )
    assert result.isolated_images == []


def test_disconnected_images_stay_in_separate_groups():
    graph = build_image_graph([pair("A", "B"), pair("C", "D")], image_names=["A", "B", "C", "D", "E"])
    result = order_images(graph)
    assert len(result.components) == 3
    assert result.isolated_images == ["E"]


def test_pair_analyzer_handles_images_without_descriptors():
    from pair_analyzer import PairAnalyzer

    class FeatureStub:
        def __init__(self, name):
            self.name = name
            self.descriptors = None
            self.keypoints = ()

    result = PairAnalyzer().analyze_pair(FeatureStub("left"), FeatureStub("right"))
    assert result.accepted is False
    assert result.reason == "insufficient_descriptors"
    assert result.match_score == 0.0


def test_pair_analyzer_compares_each_unique_pair_once():
    from pair_analyzer import PairAnalyzer

    class FeatureStub:
        def __init__(self, name):
            self.name = name
            self.descriptors = None
            self.keypoints = ()

    features = {name: FeatureStub(name) for name in ("A", "B", "C", "D")}
    results = PairAnalyzer().analyze_all_pairs(features)
    assert len(results) == 6  # 4 choose 2
    assert {(r.image_a, r.image_b) for r in results} == {
        ("A", "B"), ("A", "C"), ("A", "D"),
        ("B", "C"), ("B", "D"), ("C", "D"),
    }


def test_keypoints_and_descriptors_stay_aligned():
    import cv2
    import numpy as np
    from feature_detector import SIFTDetector

    rng = np.random.default_rng(0)
    image = np.full((300, 300), 128, np.uint8)
    for _ in range(80):
        center = (int(rng.integers(0, 300)), int(rng.integers(0, 300)))
        cv2.circle(image, center, int(rng.integers(4, 20)), int(rng.integers(0, 255)), -1)

    detector = SIFTDetector()
    features = detector.detect(image)
    # Recompute the descriptors for the keypoints in their returned order.
    _, expected = detector.sift.compute(image, features.keypoints)
    assert np.allclose(features.descriptors, expected)


def test_many_to_one_matches_are_not_accepted():
    import cv2
    import numpy as np
    from pair_analyzer import PairAnalyzer

    class FeatureStub:
        def __init__(self, name, points, descriptors):
            self.name = name
            self.keypoints = tuple(cv2.KeyPoint(float(x), float(y), 1.0) for x, y in points)
            self.descriptors = np.float32(descriptors)

    rng = np.random.default_rng(0)
    base = rng.uniform(0, 255, 128)
    # 20 different points in A all look like one single point in B.
    a = FeatureStub("A", rng.uniform(0, 500, (20, 2)), base + rng.normal(0, 1, (20, 128)))
    b = FeatureStub("B", [(10, 10), (400, 400)], [base, 255 - base])

    result = PairAnalyzer().analyze_pair(a, b)
    assert result.good_matches == 1
    assert result.accepted is False

