"""Image relationship graph utilities for Phase 05."""
from __future__ import annotations

from typing import Iterable, Optional
import networkx as nx


def _value(result, key: str, default=None):
    if isinstance(result, dict):
        return result.get(key, default)
    return getattr(result, key, default)


def build_image_graph(
    pair_results: Iterable,
    image_names: Optional[Iterable[str]] = None,
    min_score: float = 0.0,
    accepted_only: bool = True,
) -> nx.Graph:
    """Build an undirected graph; nodes are images and edges are valid overlaps."""
    graph = nx.Graph()
    if image_names is not None:
        graph.add_nodes_from(image_names)

    for result in pair_results:
        a = _value(result, "image_a")
        b = _value(result, "image_b")
        if not a or not b or a == b:
            continue
        score = float(_value(result, "match_score", 0.0) or 0.0)
        accepted = bool(_value(result, "accepted", False))
        if accepted_only and not accepted:
            continue
        if score < min_score:
            continue
        graph.add_edge(
            a, b,
            weight=score,
            good_matches=int(_value(result, "good_matches", 0) or 0),
            inliers=int(_value(result, "inliers", 0) or 0),
            inlier_ratio=float(_value(result, "inlier_ratio", 0.0) or 0.0),
            homography=_value(result, "homography"),
        )
    return graph


def get_connected_components(graph: nx.Graph) -> list[list[str]]:
    """Return connected components, largest first, with stable node ordering."""
    components = [sorted(component) for component in nx.connected_components(graph)]
    return sorted(components, key=lambda c: (-len(c), c))


def graph_summary(graph: nx.Graph) -> dict:
    components = get_connected_components(graph)
    return {
        "images": graph.number_of_nodes(),
        "overlap_pairs": graph.number_of_edges(),
        "connected_components": len(components),
        "components": components,
        "isolated_images": sorted(n for n, degree in graph.degree() if degree == 0),
    }
