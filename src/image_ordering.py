
"""Automatic ordering of overlapping images from the Phase 05 relationship graph."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable
import networkx as nx


@dataclass
class OrderingResult:
    """Ordering for every connected component in the image graph."""
    orders: list[list[Hashable]]
    components: list[list[Hashable]]
    isolated_images: list[Hashable]
    method_by_component: list[str]

    @property
    def best_order(self) -> list[Hashable]:
        return self.orders[0] if self.orders else []


def _tree_traversal_order(graph: nx.Graph, nodes: list[Hashable]) -> list[Hashable]:
    """Traverse a maximum spanning tree to order all images in a component."""
    subgraph = graph.subgraph(nodes)
    tree = nx.maximum_spanning_tree(subgraph, weight="weight")

    if len(nodes) <= 2:
        return list(nodes)

    start = min(nodes, key=lambda n: (tree.degree[n], str(n)))

    first_distances = nx.single_source_dijkstra_path_length(
        tree, start, weight="weight"
    )
    far = max(first_distances, key=first_distances.get)

    distances = nx.single_source_dijkstra_path_length(
        tree, far, weight="weight"
    )
    other = max(distances, key=distances.get)

    # DFS preorder includes branches as well as the main path.
    return (
        list(nx.dfs_preorder_nodes(tree, source=far))
        if far == other
        else _dfs_from_tree(tree, far)
    )


def _dfs_from_tree(tree: nx.Graph, start: Hashable) -> list[Hashable]:
    """Return nodes in DFS preorder starting from the given node."""
    return list(nx.dfs_preorder_nodes(tree, source=start))


def order_images(graph: nx.Graph) -> OrderingResult:
    """Order each connected image group using maximum spanning tree traversal.

    Disconnected groups remain separate.
    """
    components = [
        sorted(component, key=str)
        for component in nx.connected_components(graph)
    ]
    components.sort(key=lambda c: (-len(c), [str(x) for x in c]))

    orders = []
    methods = []

    for component in components:
        order = _tree_traversal_order(graph, component)
        orders.append(order)
        methods.append("maximum_spanning_tree_traversal")

    isolated = sorted(
        (node for node, degree in graph.degree() if degree == 0),
        key=str
    )

    return OrderingResult(
        orders,
        components,
        isolated,
        methods
    )
