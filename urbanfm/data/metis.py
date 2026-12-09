"""Deterministic METIS cores and complete one-hop induced subgraphs.

The target size describes the average *core* size, not the size of the expanded
subgraph. Every node belongs to exactly one core; halo nodes may overlap.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix


def validate_graph(adjacency: csr_matrix) -> csr_matrix:
    graph = adjacency.tocsr(copy=True)
    graph.sum_duplicates()
    graph.eliminate_zeros()
    graph.sort_indices()
    if graph.shape[0] == 0 or graph.shape[0] != graph.shape[1]:
        raise ValueError("METIS requires a nonempty square graph")
    if not np.isfinite(graph.data).all() or (graph.data <= 0).any():
        raise ValueError("graph weights must be finite and positive")
    if graph.diagonal().any():
        raise ValueError("global graph must have no self loops")
    if (graph != graph.T).nnz:
        raise ValueError("global graph must be symmetric")
    return graph




def validate_partitions(graph, indices, masks, cores) -> None:
    """Check exact core coverage and exact, uncapped one-hop expansion."""
    if not indices or not (len(indices) == len(masks) == len(cores)):
        raise ValueError("partition file lengths disagree or are empty")
    covered = []
    for nodes, mask, core in zip(indices, masks, cores, strict=True):
        nodes = np.asarray(nodes, dtype=np.int64)
        core = np.asarray(core, dtype=np.int64)
        mask = np.asarray(mask)
        if nodes.ndim != 1 or core.ndim != 1 or len(core) == 0:
            raise ValueError("each patch needs a nonempty one-dimensional core")
        if mask.shape != nodes.shape or not np.isin(mask, [0, 1]).all():
            raise ValueError("invalid core mask")
        if len(np.unique(nodes)) != len(nodes):
            raise ValueError("expanded patch repeats a node")
        if nodes.min() < 0 or nodes.max() >= graph.shape[0]:
            raise ValueError("patch index outside global graph")
        if not np.array_equal(nodes[: len(core)], core):
            raise ValueError("core nodes must precede halo nodes")
        if not np.array_equal(nodes[mask.astype(bool)], core):
            raise ValueError("core mask does not match core membership")
        expected = np.union1d(core, graph[core].indices)
        if not np.array_equal(np.sort(nodes), expected):
            raise ValueError("patch must contain exactly core plus all one-hop neighbours")
        covered.extend(core.tolist())
    if not np.array_equal(np.sort(covered), np.arange(graph.shape[0])):
        raise ValueError("every global node must belong to exactly one core")
