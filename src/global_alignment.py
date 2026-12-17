"""Phase 06: align all connected images in the reference image's coordinate system.

Inputs come from earlier phases; nothing is detected, matched or estimated here.

    images:       list of loaded images (Phase 01)
    homographies: {(i, j): H}, H maps points of image i to image j (Phase 04)
    weights:      {(i, j): score}, higher is better, e.g. inlier count (Phase 05)
"""
import heapq
from dataclasses import dataclass

import cv2
import networkx as nx
import numpy as np

from image_warper import compute_canvas, corners_of, warp_with_mask


@dataclass
class AlignmentResult:
    reference: int
    transforms: dict   # index -> 3x3 matrix, image -> canvas (translation included)
    warped: dict       # index -> image on the canvas
    masks: dict        # index -> bool mask (True = valid pixel), used by Phase 07
    canvas_size: tuple # (width, height)
    skipped: list      # indices that could not be placed


def _build_graph(n_images, homographies, weights):
    graph = nx.Graph()
    graph.add_nodes_from(range(n_images))
    for (i, j), H in homographies.items():
        if H is None or i == j:
            continue
        H = np.asarray(H, dtype=np.float64)
        if H.shape != (3, 3) or not np.isfinite(H).all() or np.linalg.matrix_rank(H) < 3:
            continue
        w = float((weights or {}).get((i, j), 1.0))
        if not graph.has_edge(i, j) or w > graph[i][j]["weight"]:
            graph.add_edge(i, j, weight=w, src=i, H=H)
    return graph


def _pairwise(graph, src, dst):
    """Homography src -> dst, inverting the stored one if needed."""
    edge = graph[src][dst]
    return edge["H"] if edge["src"] == src else np.linalg.inv(edge["H"])


def choose_reference(graph):
    """Center of the strongest spanning tree of the largest group.

    A central reference means shorter transform chains and less distortion.
    """
    component = max(nx.connected_components(graph), key=len)
    tree = nx.maximum_spanning_tree(graph.subgraph(component))
    return min(
        nx.center(tree),
        key=lambda n: (-graph.degree(n, weight="weight"), n),
    )


def is_stable(image, H, min_area_ratio=0.1, max_area_ratio=10.0):
    """Reject transforms that flip, fold or extremely stretch an image."""
    if not np.isfinite(H).all():
        return False
    corners = corners_of(image)
    homogeneous = np.c_[corners.reshape(-1, 2), np.ones(4)] @ H.T
    if np.any(homogeneous[:, 2] <= 1e-6):  # a corner crosses the horizon
        return False
    quad = (homogeneous[:, :2] / homogeneous[:, 2:]).astype(np.float32)
    if not cv2.isContourConvex(quad):
        return False
    # Signed area: negative means the image was mirrored.
    ratio = cv2.contourArea(quad, oriented=True) / cv2.contourArea(
        corners.astype(np.float32), oriented=True
    )
    return min_area_ratio <= ratio <= max_area_ratio


def compose_transforms(images, graph, reference):
    """Chain homographies outward from the reference, strongest edges first.

    If a chain is unstable, another path to the same image is tried.
    """
    transforms = {reference: np.eye(3)}
    queue = []

    def push(node):
        for nb in graph.neighbors(node):
            if nb not in transforms:
                heapq.heappush(queue, (-graph[node][nb]["weight"], node, nb))

    push(reference)
    while queue:
        _, parent, child = heapq.heappop(queue)
        if child in transforms:
            continue
        H = transforms[parent] @ _pairwise(graph, child, parent)
        if abs(H[2, 2]) < 1e-10:
            continue
        H = H / H[2, 2]
        if is_stable(images[child], H):
            transforms[child] = H
            push(child)
    return transforms


def align_images(images, homographies, weights=None, reference=None):
    """Run the whole Phase 06 pipeline."""
    if not images:
        raise ValueError("No images to align.")

    graph = _build_graph(len(images), homographies, weights)
    if reference is None:
        reference = choose_reference(graph)

    to_reference = compose_transforms(images, graph, reference)
    T, canvas_size = compute_canvas(
        [images[i] for i in to_reference], list(to_reference.values())
    )

    transforms, warped, masks = {}, {}, {}
    for i, H in to_reference.items():
        transforms[i] = T @ H
        warped[i], masks[i] = warp_with_mask(images[i], transforms[i], canvas_size)

    skipped = [i for i in range(len(images)) if i not in transforms]
    return AlignmentResult(reference, transforms, warped, masks, canvas_size, skipped)
