"""Topology contexts for the topology-conditioned UrbanFM backbone.

The foundation data protocol cuts every city into spatial patches.
This module turns each patch into topology tensors. A dataset may
provide a sparse graph as ``<dataset>_adjacency.npz``, including a native road
graph or a sparse global coordinate/grid graph prepared by
``scripts.prepare_napl_global_graphs``. Patches use induced subgraphs of
that dataset graph. Without a graph file, topology falls back to coordinate kNN.
``local_knn`` explicitly rebuilds each patch graph from its coordinates even
with a saved global graph. Each patch supplies:

* a normalized adjacency matrix;
* a 10-column structural descriptor with fixed semantics across datasets; and
* optionally, WIRE spectral coordinates computed from the same raw patch graph.

The descriptor follows the SAT encoding used by the NAPL variant in OpenCity.
It deliberately contains no dataset or global node identifier, so the same
backbone can generate node-adaptive parameters for unseen cities at test time.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix, diags, load_npz

from urbanfm.data.common import dataset_file

SAT_FEATURE_DIM = 10
SAT_HOPS = 3
SAT_WALK_STEPS = (2, 3)


def _pairwise_distance(coordinates: np.ndarray) -> np.ndarray:
    """Return Euclidean grid distance or Haversine distance in kilometres."""

    coordinates = np.asarray(coordinates, dtype=np.float64)
    latitudes = coordinates[:, 0]
    longitudes = coordinates[:, 1]
    is_grid = (
        np.allclose(coordinates, np.round(coordinates))
        and np.ptp(latitudes) <= 256
        and np.ptp(longitudes) <= 256
    )
    if is_grid:
        delta = coordinates[:, None, :] - coordinates[None, :, :]
        return np.sqrt(np.square(delta).sum(axis=-1))

    latitude_radians = np.deg2rad(latitudes)
    longitude_radians = np.deg2rad(longitudes)
    latitude_delta = latitude_radians[:, None] - latitude_radians[None, :]
    longitude_delta = longitude_radians[:, None] - longitude_radians[None, :]
    haversine = (
        np.sin(latitude_delta / 2.0) ** 2
        + np.cos(latitude_radians[:, None])
        * np.cos(latitude_radians[None, :])
        * np.sin(longitude_delta / 2.0) ** 2
    )
    return 6371.0 * 2.0 * np.arctan2(
        np.sqrt(haversine), np.sqrt(np.maximum(1.0 - haversine, 0.0))
    )


def knn_adjacency(coordinates: np.ndarray, neighbours: int = 4) -> np.ndarray:
    """Build a symmetric, distance-weighted kNN graph for one spatial patch."""

    node_count = len(coordinates)
    adjacency = np.zeros((node_count, node_count), dtype=np.float64)
    if node_count <= 1:
        return adjacency

    distance = _pairwise_distance(coordinates)
    np.fill_diagonal(distance, np.inf)
    neighbours = min(max(int(neighbours), 1), node_count - 1)
    nearest = np.argpartition(distance, kth=neighbours - 1, axis=1)[:, :neighbours]
    positive = distance[np.isfinite(distance) & (distance > 0)]
    scale = np.median(positive) if positive.size else 1.0
    for node in range(node_count):
        selected = nearest[node]
        adjacency[node, selected] = np.exp(-np.square(distance[node, selected] / scale))
    return np.maximum(adjacency, adjacency.T)


def normalize_with_self_loops(adjacency: np.ndarray) -> np.ndarray:
    """Return OpenCity's topology operator ``I + D^-1/2 A D^-1/2``."""

    adjacency = np.asarray(adjacency, dtype=np.float64)
    degree = adjacency.sum(axis=1)
    inverse_sqrt = 1.0 / np.sqrt(np.maximum(degree, 1e-12))
    normalized = (
        np.eye(adjacency.shape[0], dtype=np.float64)
        + inverse_sqrt[:, None] * adjacency * inverse_sqrt[None, :]
    )
    return normalized.astype(np.float32)


def _reachable_within_hops(adjacency: csr_matrix, hops: int):
    """Return cumulative binary reachability and neighbourhood sizes."""

    node_count = adjacency.shape[0]
    identity = diags(np.ones(node_count), format="csr")
    base = (adjacency + identity).tocsr()
    if base.nnz:
        base.data.fill(1.0)
    reachability = identity
    sizes = []
    for _ in range(hops):
        reachability = (reachability @ base).tocsr()
        if reachability.nnz:
            reachability.data.fill(1.0)
        reachability.eliminate_zeros()
        reachability.sort_indices()
        sizes.append(np.diff(reachability.indptr).astype(np.float64))
    return reachability, sizes


def _lazy_return_probabilities(
    adjacency: csr_matrix,
    root: int,
    steps: tuple[int, ...] = SAT_WALK_STEPS,
) -> np.ndarray:
    """Compute weighted lazy-walk return probabilities for one root node."""

    node_count = adjacency.shape[0]
    row_sum = np.asarray(adjacency.sum(axis=1)).ravel()
    non_sink = row_sum > 0.0
    inverse_degree = np.zeros(node_count, dtype=np.float64)
    inverse_degree[non_sink] = 1.0 / row_sum[non_sink]
    stay_probability = np.where(non_sink, 0.5, 1.0)
    transition = (
        0.5 * (diags(inverse_degree) @ adjacency)
        + diags(stay_probability)
    ).tocsr()

    state = np.zeros(node_count, dtype=np.float64)
    state[root] = 1.0
    returns = np.zeros(len(steps), dtype=np.float64)
    step_indices = {step: index for index, step in enumerate(steps)}
    for step in range(1, max(steps) + 1):
        state = transition.T @ state
        if step in step_indices:
            returns[step_indices[step]] = state[root]
    return returns


def sat_structural_encoding(adjacency: np.ndarray) -> np.ndarray:
    """Create a fixed 10-feature SAT descriptor for an undirected graph."""

    adjacency = np.asarray(adjacency, dtype=np.float64)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError(
            f"adjacency must be a square matrix, got shape {adjacency.shape}"
        )
    if not np.isfinite(adjacency).all():
        raise ValueError("adjacency must contain only finite values")
    if not np.allclose(adjacency, adjacency.T, rtol=1e-5, atol=1e-8):
        raise ValueError("SAT structural encoding requires symmetric adjacency")

    node_count = adjacency.shape[0]
    if node_count == 0:
        return np.zeros((0, SAT_FEATURE_DIM), dtype=np.float32)

    weights = np.abs(adjacency).copy()
    np.fill_diagonal(weights, 0.0)
    weighted = csr_matrix(weights)
    weighted.eliminate_zeros()
    binary = weighted.copy()
    if binary.nnz:
        binary.data.fill(1.0)

    degree = np.diff(binary.indptr).astype(np.float64)
    strength = np.asarray(weighted.sum(axis=1)).ravel()

    features = np.zeros((node_count, SAT_FEATURE_DIM), dtype=np.float64)
    features[:, 0] = np.log1p(degree)
    features[:, 1] = np.log1p(strength)

    reachability, neighbourhood_sizes = _reachable_within_hops(
        binary, SAT_HOPS
    )
    features[:, 2] = (
        np.log1p(neighbourhood_sizes[1])
        - np.log1p(neighbourhood_sizes[0])
    )
    features[:, 3] = (
        np.log1p(neighbourhood_sizes[2])
        - np.log1p(neighbourhood_sizes[1])
    )
    # A constant channel lets the first GIN aggregation recover weighted degree.
    features[:, 4] = 1.0

    for node in range(node_count):
        ego_nodes = reachability[node].indices
        root = int(np.searchsorted(ego_nodes, node))
        ego_weights = weighted[ego_nodes, :][:, ego_nodes].tocsr()
        ego_binary = binary[ego_nodes, :][:, ego_nodes].tocsr()
        possible_edges = len(ego_nodes) * (len(ego_nodes) - 1)
        if possible_edges > 0:
            features[node, 5] = ego_binary.nnz / possible_edges
        features[node, 6:8] = _lazy_return_probabilities(ego_weights, root)
        if ego_weights.nnz:
            log_weights = np.log1p(ego_weights.data)
            features[node, 8] = log_weights.mean()
            features[node, 9] = log_weights.var()
    return features.astype(np.float32)


def build_partition_topologies(
    dataset_root: str | Path,
    dataset_name: str,
    spatial_indices: Sequence[Sequence[int]],
    neighbours: int = 4,
    *,
    graph_mode: str = "auto",
    wire_dim: int | None = None,
    wire_cache_path: str | Path | None = None,
) -> list[tuple[torch.Tensor, ...]]:
    """Build adjacency and SAT from the same real-node patch graph.

    ``auto`` prefers the saved global graph. ``local_knn`` uses the released
    patch-local kNN/median-distance Gaussian rule. Padding is added later.
    When ``wire_dim`` is supplied, each context also contains cached spectral
    positions computed from that same raw graph, before normalization.
    """

    if graph_mode not in {"auto", "local_knn"}:
        raise ValueError("topology_graph_mode must be auto or local_knn")
    if graph_mode == "local_knn" and (
        not isinstance(neighbours, (int, np.integer))
        or isinstance(neighbours, bool)
        or neighbours < 1
    ):
        raise ValueError("local_knn requires a positive integer topology_k")

    spatial_path = dataset_file(dataset_root, dataset_name, "spatial")
    spatial_frame = pd.read_pickle(spatial_path)
    required = {"Latitude", "Longitude"}
    missing = required.difference(spatial_frame.columns)
    if missing:
        raise ValueError(f"{spatial_path} is missing columns: {sorted(missing)}")
    coordinates = spatial_frame[["Latitude", "Longitude"]].to_numpy(
        dtype=np.float64
    )
    rebuild = graph_mode == "local_knn"
    if rebuild and not np.isfinite(coordinates).all():
        raise ValueError(f"{spatial_path} contains nonfinite coordinates")

    adjacency_path = (
        Path(dataset_root)
        / dataset_name
        / f"{dataset_name}_adjacency.npz"
    )
    graph_adjacency = None
    if not rebuild and adjacency_path.is_file():
        graph_adjacency = load_npz(adjacency_path).tocsr().astype(np.float64)
        expected_shape = (len(coordinates), len(coordinates))
        if graph_adjacency.shape != expected_shape:
            raise ValueError(
                f"{adjacency_path} has shape {graph_adjacency.shape}, "
                f"expected {expected_shape}"
            )
        if graph_adjacency.data.size and not np.isfinite(
            graph_adjacency.data
        ).all():
            raise ValueError(f"{adjacency_path} contains NaN or infinity")
        if graph_adjacency.data.size and (graph_adjacency.data < 0).any():
            raise ValueError(f"{adjacency_path} contains negative edge weights")
        # NAPL's SAT descriptor is defined on an undirected graph. Road graph
        # files may be directed, so use their union while retaining weights.
        graph_adjacency = graph_adjacency.maximum(graph_adjacency.T).tocsr()
        graph_adjacency = graph_adjacency - diags(
            graph_adjacency.diagonal()
        )
        graph_adjacency.eliminate_zeros()

    contexts = []
    for patch_index, nodes in enumerate(spatial_indices):
        nodes = np.asarray(nodes, dtype=np.int64)
        if nodes.ndim != 1 or len(nodes) == 0:
            raise ValueError(
                f"spatial patch {patch_index} in {spatial_path} must be non-empty"
            )
        if nodes.min() < 0 or nodes.max() >= len(coordinates):
            raise IndexError(
                f"spatial patch {patch_index} in {spatial_path} has invalid node indices"
            )
        if graph_adjacency is None:
            raw_adjacency = knn_adjacency(
                coordinates[nodes], neighbours=neighbours
            )
        else:
            raw_adjacency = graph_adjacency[nodes][:, nodes].toarray()
            np.fill_diagonal(raw_adjacency, 0.0)
        context = (
            torch.from_numpy(normalize_with_self_loops(raw_adjacency)),
            torch.from_numpy(sat_structural_encoding(raw_adjacency)),
        )
        if wire_dim is not None:
            raise ValueError("Spectral variants are not part of these experiments")
        contexts.append(context)
    return contexts


__all__ = [
    "SAT_FEATURE_DIM",
    "build_partition_topologies",
    "knn_adjacency",
    "normalize_with_self_loops",
    "sat_structural_encoding",
]
