"""Load fixed or METIS partitions and pad real subgraphs at batch assembly."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import load_npz

from urbanfm.data.common import load_pickle, partition_file
from urbanfm.data.metis import validate_graph, validate_partitions


def load_spatial_partitions(
    root, name, size, node_count, *, require_mask=True, metis_context_mode="core_halo"
):
    """Validate saved METIS partitions, then select the requested runtime context.

    Core uses the same unique cores without changing partition files. Select
    nodes before building topology, normalization statistics, or temporal samples.
    """
    if metis_context_mode not in {"core_halo", "core"}:
        raise ValueError("metis_context_mode must be core_halo or core")
    directory = Path(root) / name
    manifest_path = directory / f"partition_{size}.json"
    indices = load_pickle(partition_file(root, name, "index", size))
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if (
            manifest.get("generator") != "urbanfm.metis_one_hop"
            or manifest.get("target_core_size") != size
            or manifest.get("halo_hops") != 1
        ):
            raise ValueError(f"{manifest_path}: unsupported METIS partition metadata")
        masks = load_pickle(partition_file(root, name, "mask", size))
        cores = load_pickle(partition_file(root, name, "core_index", size))
        graph = validate_graph(load_npz(directory / f"{name}_adjacency.npz"))
        if graph.shape != (node_count, node_count):
            raise ValueError(f"{name}: METIS graph and temporal nodes do not align")
        validate_partitions(graph, indices, masks, cores)
        if metis_context_mode == "core":
            indices = cores
            masks = [[1] * len(core) for core in cores]
        return (
            tuple(np.asarray(nodes, dtype=np.int64) for nodes in indices),
            tuple(np.asarray(mask, dtype=np.int64) for mask in masks),
            True,
        )

    if metis_context_mode == "core":
        raise ValueError(f"{name}: core requires saved METIS partitions")
    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim != 2 or indices.shape[1] != size:
        raise ValueError(f"{name} spatial partitions must have shape [patches, {size}]")
    if indices.size and (indices.min() < 0 or indices.max() >= node_count):
        raise IndexError(f"{name} spatial partitions contain invalid node indices")
    masks = None
    if require_mask:
        masks = np.asarray(load_pickle(partition_file(root, name, "mask", size)), dtype=np.int64)
        if masks.shape != indices.shape:
            raise ValueError(f"{name} spatial masks must align with partitions")
    return indices, masks, False


def collate_metis(samples):
    """Pad only at the end; core masks never substitute for real-node masks.

    Topology tensors were computed on each real induced subgraph, before this
    function. The padded adjacency block has no edges or self loops.
    """
    if not samples:
        raise ValueError("cannot collate an empty METIS batch")
    maximum = max(sample["x"].shape[1] for sample in samples)
    result = {key: [] for key in samples[0]}
    valid = []
    for sample in samples:
        nodes = sample["x"].shape[1]
        extra = maximum - nodes
        if sample.keys() != samples[0].keys():
            raise ValueError("METIS samples must use the same task contract")
        for key, value in sample.items():
            if key == "adjacency":
                value = F.pad(value, (0, extra, 0, extra))
            elif key in {"structural_features", "spectral_positions"}:
                value = F.pad(value, (0, 0, 0, extra))
            else:  # Inputs, targets and temporal/core masks use [channels, nodes, time].
                value = F.pad(value, (0, 0, 0, extra))
            result[key].append(value)
        valid.append(torch.arange(maximum) < nodes)
    batch = {key: torch.stack(values) for key, values in result.items()}
    batch["valid_mask"] = torch.stack(valid)
    return batch
