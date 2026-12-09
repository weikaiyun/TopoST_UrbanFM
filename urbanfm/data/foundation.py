"""基础模型预训练与下游数据集预处理。

原始时间文件是 ``[时间, 节点]`` 的 pandas DataFrame。首先转换成
``[T,N,3]`` 的数值/日内时间/星期特征，再切分时间窗口，最终把每个样本排列成
模型布局 ``[3,N,T]``。空间分区文件提供节点索引和测试计分掩码；固定分区共享
固定空间窗口，METIS 分区则由 collate 在每个 batch 内动态补齐。

窗口顺序、划分边界、掩码种子和字典键都属于实验协议，而不是无关紧要的实现细节。
这里将其显式写出，以保证重新训练按已发布流水线的相同顺序消费样本。
所有带时间戳的数据集入口会过滤跨断档窗口，保留原切分边界和 stride 锚点。
"""

from __future__ import annotations

import bisect
import gc
import json
import os
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from urbanfm.data.baseline_ratio import BaselineRatioHistory, validate_ratio_options
from urbanfm.data.common import dataset_file, load_pickle
from urbanfm.data.patches import collate_metis, load_spatial_partitions
from urbanfm.data.temporal import continuous_window_starts
from urbanfm.data.topology import build_partition_topologies
from urbanfm.runtime import is_main_process


def resolve_pretrain_sources(
    pretrain_data_path: str | Path,
    exclude_datasets: Sequence[str] | str | None = None,
) -> list[str]:
    """保留文件系统发现顺序，在加载数据前排除指定预训练目录。"""

    root = Path(pretrain_data_path)
    available = [
        name
        for name in os.listdir(root)
        if (root / name).is_dir() and not name.startswith(".")
    ]
    if exclude_datasets is None:
        return available
    if isinstance(exclude_datasets, str):
        exclude_datasets = exclude_datasets.split(",")
    if not isinstance(exclude_datasets, (list, tuple)) or any(
        not isinstance(name, str) for name in exclude_datasets
    ):
        raise ValueError("pretrain_exclude_datasets must be a list of names or comma-separated string")
    excluded = {name.strip() for name in exclude_datasets if name.strip()}
    missing = excluded.difference(available)
    if missing:
        raise ValueError("unknown excluded pretraining datasets: " + ", ".join(sorted(missing)))
    selected = [name for name in available if name not in excluded]
    if excluded and not selected:
        raise ValueError("pretrain_exclude_datasets excludes every pretraining dataset")
    if excluded and is_main_process():
        print(
            f"Pretraining datasets: {len(selected)}/{len(available)}; "
            f"excluded: {', '.join(sorted(excluded))}"
        )
    return selected


def _progress(values: Sequence[str] | Iterable[str]):
    """只在负责输出的进程上显示数据集级进度。"""

    return tqdm(values) if is_main_process() else values


def _spatial_mask(indices, time_steps: int) -> torch.Tensor:
    """沿时间轴重复节点有效性标记，得到 ``[1,N,T]`` 掩码。"""

    return torch.tensor(indices).unsqueeze(0).unsqueeze(2).repeat(1, 1, time_steps)


def _partition_contexts(
    root, name, indices, is_metis, include_topology, rope_type, dim, cache_path,
    *, topology_k, graph_mode,
):
    """Build the real-node graph once for adjacency, SAT and optional local WIRE."""
    if rope_type not in {"index", "wire", "none"}:
        raise ValueError("spatial_rope_type must be index, wire, or none")
    if rope_type == "wire" and (not is_metis or not include_topology):
        raise ValueError("WIRE currently requires METIS partitions and the NAPL backbone")
    use_wire = rope_type == "wire"
    options = {"wire_dim": dim, "wire_cache_path": cache_path} if use_wire else {}
    contexts = (
        tuple(build_partition_topologies(
            root, name, indices, neighbours=topology_k, graph_mode=graph_mode, **options
        ))
        if include_topology else None
    )
    if use_wire:
        return tuple(context[:2] for context in contexts), tuple(context[2] for context in contexts)
    return contexts, None


_TEMPORAL_CACHE_SCHEMA = 2
_IMPUTATION_MASK_CACHE_SCHEMA = 1


@dataclass(frozen=True)
class _PretrainSource:
    """Small, pickle-friendly index for one memory-mapped source."""

    name: str
    values_path: str
    calendar_path: str
    spatial_indices: np.ndarray | tuple[np.ndarray, ...]
    time_count: int
    temporal_starts: range | np.ndarray
    window_count: int
    sample_count: int
    topology_contexts: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None
    spectral_positions: tuple[torch.Tensor, ...] | None = None
    spatial_masks: np.ndarray | tuple[np.ndarray, ...] | None = None

    @property
    def patch_count(self) -> int:
        return len(self.spatial_indices)


def _cache_signature(source_path: Path) -> dict[str, int]:
    stat = source_path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _cache_is_current(
    metadata_path: Path,
    values_path: Path,
    calendar_path: Path,
    source_path: Path,
) -> bool:
    timestamps_path = values_path.parent / "timestamps.npy"
    if (
        not metadata_path.is_file()
        or not values_path.is_file()
        or not calendar_path.is_file()
        or not timestamps_path.is_file()
    ):
        return False
    try:
        with metadata_path.open(encoding="utf-8") as file:
            metadata = json.load(file)
        if metadata.get("schema_version") != _TEMPORAL_CACHE_SCHEMA:
            return False
        if metadata.get("source") != _cache_signature(source_path):
            return False
        values = np.load(values_path, mmap_mode="r", allow_pickle=False)
        calendar = np.load(calendar_path, mmap_mode="r", allow_pickle=False)
        timestamps = np.load(timestamps_path, mmap_mode="r", allow_pickle=False)
        return (
            values.ndim == 2
            and calendar.shape == (values.shape[0], 2)
            and timestamps.shape == (values.shape[0],)
            and timestamps.dtype == np.dtype("datetime64[ns]")
            and int(metadata.get("time_count", -1)) == values.shape[0]
            and int(metadata.get("node_count", -1)) == values.shape[1]
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def _atomic_save_npy(path: Path, values: np.ndarray) -> None:
    """Write an NPY file atomically without materializing another full array."""

    temporary = tempfile.NamedTemporaryFile(
        mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            np.save(temporary, values, allow_pickle=False)
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def _atomic_save_json(path: Path, values: dict[str, object]) -> None:
    temporary = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            json.dump(values, temporary)
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def _ensure_temporal_cache(
    dataset_root: Path,
    dataset_name: str,
    cache_root: Path,
) -> tuple[Path, Path, int, int]:
    """Create compact source arrays once, then return mmap-compatible paths."""

    source_path = dataset_file(dataset_root, dataset_name, "temporal")
    source_cache = cache_root / dataset_name
    source_cache.mkdir(parents=True, exist_ok=True)
    values_path = source_cache / "values.npy"
    calendar_path = source_cache / "calendar.npy"
    timestamps_path = source_cache / "timestamps.npy"
    metadata_path = source_cache / "metadata.json"
    lock_path = source_cache / "build.lock"

    # DDP ranks and concurrent runs may discover a missing cache together.
    # The metadata is installed last, so readers never accept partial arrays.
    with lock_path.open("a+b") as lock_file:
        try:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        except ImportError as error:  # pragma: no cover - the project targets Linux
            raise RuntimeError("pretraining cache creation requires POSIX file locks") from error

        if not _cache_is_current(
            metadata_path, values_path, calendar_path, source_path
        ):
            if is_main_process():
                print(f"Building temporal mmap cache: {dataset_name}")
            frame = load_pickle(source_path)
            values = frame.to_numpy(copy=False)
            if values.ndim != 2 or not np.issubdtype(values.dtype, np.number):
                raise ValueError(
                    f"{source_path} must contain a two-dimensional numeric frame"
                )
            timestamps = np.asarray(frame.index.values, dtype="datetime64[ns]")
            time_of_day = np.asarray(
                (timestamps - timestamps.astype("datetime64[D]"))
                / np.timedelta64(1, "D"),
                dtype=np.float32,
            )
            day_of_week = np.asarray(frame.index.dayofweek, dtype=np.float32) / 7
            calendar = np.column_stack((time_of_day, day_of_week)).astype(
                np.float32, copy=False
            )
            _atomic_save_npy(values_path, values)
            _atomic_save_npy(calendar_path, calendar)
            _atomic_save_npy(timestamps_path, timestamps)
            _atomic_save_json(
                metadata_path,
                {
                    "schema_version": _TEMPORAL_CACHE_SCHEMA,
                    "source": _cache_signature(source_path),
                    "time_count": int(values.shape[0]),
                    "node_count": int(values.shape[1]),
                },
            )
            del calendar, day_of_week, time_of_day, timestamps, values, frame
            gc.collect()

    values = np.load(values_path, mmap_mode="r", allow_pickle=False)
    return values_path, calendar_path, int(values.shape[0]), int(values.shape[1])


def _cached_window_starts(values_path: Path, starts, temporal_window: int, name: str):
    timestamps = np.load(values_path.parent / "timestamps.npy", mmap_mode="r", allow_pickle=False)
    filtered = continuous_window_starts(starts, temporal_window, timestamps)
    removed = len(starts) - len(filtered)
    if removed and is_main_process():
        print(f"Filtered {removed} discontinuous {temporal_window}-step windows: {name}")
    return filtered


class LazyFoundationTrainDataset(Dataset):
    """Construct pretraining windows on demand from shared memory-mapped arrays.

    Only source metadata, spatial indices, and one topology context per patch stay
    resident. Each worker maps the compact source arrays and materializes only the
    sample requested by the DataLoader.
    """

    def __init__(
        self,
        pretrain_data_path: str | Path,
        spatial_window: int,
        temporal_window: int,
        stride: int = 1,
        scaling_ratio: float = 1.0,
        include_topology: bool = False,
        topology_k: int = 4,
        cache_path: str | Path | None = None,
        spatial_rope_type: str = "index",
        wire_dim: int = 8,
        wire_cache_path: str | Path | None = None,
        exclude_datasets: Sequence[str] | str | None = None,
        topology_graph_mode: str = "auto",
        metis_context_mode: str = "core_halo",
        use_baseline_ratio: bool = False,
        k_days: int = 7,
    ) -> None:
        validate_ratio_options(use_baseline_ratio, k_days)
        self.use_baseline_ratio = use_baseline_ratio
        self.ratio_histories = {}
        if temporal_window <= 0 or stride <= 0:
            raise ValueError("temporal window and stride must be positive")
        # The released generator accepts this value without subsampling.
        _ = scaling_ratio
        root = Path(pretrain_data_path)
        cache_root = (
            Path(cache_path)
            if cache_path
            else root.parent / ".urbanfm_cache" / root.name
        )
        source_names = resolve_pretrain_sources(root, exclude_datasets)
        cache_root_resolved = cache_root.resolve()
        source_names = [
            name
            for name in source_names
            if (root / name).resolve() != cache_root_resolved
        ]
        self.temporal_window = int(temporal_window)
        self.stride = int(stride)
        self.sources: list[_PretrainSource] = []
        self._cumulative_samples: list[int] = []
        self._mapped_arrays: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        formats = set()

        sample_total = 0
        for name in _progress(source_names):
            values_path, calendar_path, time_count, node_count = (
                _ensure_temporal_cache(root, name, cache_root)
            )
            if use_baseline_ratio:
                self.ratio_histories[name] = BaselineRatioHistory(values_path, k_days)
            spatial_indices, spatial_masks, is_metis = load_spatial_partitions(
                root, name, spatial_window, node_count, require_mask=include_topology,
                metis_context_mode=metis_context_mode,
            )
            formats.add(is_metis)
            if is_metis and not include_topology:
                raise ValueError("METIS batches require the urbanfm_napl topology backbone")
            topology_contexts, positions = _partition_contexts(
                root, name, spatial_indices, is_metis, include_topology,
                spatial_rope_type, wire_dim, wire_cache_path,
                topology_k=topology_k, graph_mode=topology_graph_mode,
            )
            temporal_starts = _cached_window_starts(
                values_path,
                range(0, max(0, time_count - self.temporal_window + 1), self.stride),
                self.temporal_window,
                name,
            )
            window_count = len(temporal_starts)
            source_sample_count = window_count * len(spatial_indices)
            self.sources.append(
                _PretrainSource(
                    name=name,
                    values_path=str(values_path),
                    calendar_path=str(calendar_path),
                    spatial_indices=spatial_indices,
                    time_count=time_count,
                    temporal_starts=temporal_starts,
                    window_count=window_count,
                    sample_count=source_sample_count,
                    topology_contexts=topology_contexts,
                    spectral_positions=positions,
                    spatial_masks=spatial_masks,
                )
            )
            sample_total += source_sample_count
            self._cumulative_samples.append(sample_total)
        if len(formats) > 1:
            raise ValueError("pretraining pools must not mix fixed and METIS partition formats")
        self.is_metis = True in formats
        self.collate_fn = collate_metis if self.is_metis else None
        self._patch_node_counts = tuple(
            np.asarray([len(nodes) for nodes in source.spatial_indices], dtype=np.int64)
            for source in self.sources
        )

    def __getstate__(self):
        state = self.__dict__.copy()
        # Reopen mappings inside spawned workers instead of serializing mmap handles.
        state["_mapped_arrays"] = {}
        return state

    def __len__(self) -> int:
        return self._cumulative_samples[-1] if self._cumulative_samples else 0

    def spatial_node_counts(self, indices: Sequence[int]) -> np.ndarray:
        """Look up expanded patch widths using metadata, without reading windows."""
        indices = np.asarray(indices, dtype=np.int64)
        if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= len(self)):
            raise IndexError("pretraining sample indices must be a valid one-dimensional sequence")
        source_indices = np.searchsorted(self._cumulative_samples, indices, side="right")
        counts = np.empty(len(indices), dtype=np.int64)
        for source_index in np.unique(source_indices):
            selected = source_indices == source_index
            source_start = self._cumulative_samples[source_index - 1] if source_index else 0
            patches = (indices[selected] - source_start) % self.sources[source_index].patch_count
            counts[selected] = self._patch_node_counts[source_index][patches]
        return counts

    def _arrays(self, source_index: int) -> tuple[np.ndarray, np.ndarray]:
        arrays = self._mapped_arrays.get(source_index)
        if arrays is None:
            source = self.sources[source_index]
            arrays = (
                np.load(source.values_path, mmap_mode="r", allow_pickle=False),
                np.load(source.calendar_path, mmap_mode="r", allow_pickle=False),
            )
            self._mapped_arrays[source_index] = arrays
        return arrays

    def __getitem__(self, index: int):
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        source_index = bisect.bisect_right(self._cumulative_samples, index)
        source_start = (
            self._cumulative_samples[source_index - 1] if source_index else 0
        )
        source = self.sources[source_index]
        local_index = index - source_start
        temporal_rank, patch_index = divmod(local_index, source.patch_count)
        start = source.temporal_starts[temporal_rank]
        stop = start + self.temporal_window
        nodes = source.spatial_indices[patch_index]
        values, calendar = self._arrays(source_index)

        # Advanced node indexing creates exactly one small value window. Calendar
        # channels are expanded only for this sample, never for the whole source.
        value_window = torch.from_numpy(
            np.array(values[start:stop][:, nodes], copy=True)
        ).transpose(0, 1)
        calendar_window = torch.from_numpy(
            np.array(calendar[start:stop], copy=True)
        )
        node_count = len(nodes)
        sample = torch.cat(
            (
                value_window.unsqueeze(0),
                calendar_window[:, 0].expand(node_count, -1).unsqueeze(0),
                calendar_window[:, 1].expand(node_count, -1).unsqueeze(0),
            ),
            dim=0,
        )
        if self.use_baseline_ratio:
            ratio = self.ratio_histories[source.name](values, start, stop, nodes)
            sample = torch.cat((sample, torch.from_numpy(ratio)), dim=0)
        if source.topology_contexts is None:
            return sample
        adjacency, structural_features = source.topology_contexts[patch_index]
        if self.is_metis:
            result = {
                "x": sample,
                "spatial_mask": _spatial_mask(
                    source.spatial_masks[patch_index], self.temporal_window
                ).bool(),
                "adjacency": adjacency,
                "structural_features": structural_features,
            }
            if source.spectral_positions is not None:
                result["spectral_positions"] = source.spectral_positions[patch_index]
            return result
        return (
            sample,
            _spatial_mask(source.spatial_masks[patch_index], self.temporal_window).bool(),
            adjacency,
            structural_features,
        )








def _forecasting_split_bounds(
    time_count: int,
    train_val_test_rate: Sequence[float],
    split: str,
    few_shot_ratio: float,
) -> tuple[int, int]:
    """Return chronological bounds for a downstream forecasting split.

    ``few_shot_ratio`` is an absolute fraction of the full timeline, matching
    the released foundation-model data protocol. The selected prefix is capped
    at the end of the nominal training split; validation and test bounds never
    move when the tuning fraction changes.
    """

    if len(train_val_test_rate) != 3:
        raise ValueError("train/validation/test ratios must contain three values")
    if any(rate < 0 for rate in train_val_test_rate):
        raise ValueError("train/validation/test ratios must be non-negative")
    if not np.isclose(sum(train_val_test_rate), 1.0):
        raise ValueError("train/validation/test ratios must sum to 1")
    if not 0 < few_shot_ratio <= 1:
        raise ValueError("few_shot_ratio must be in the interval (0, 1]")

    train_rate, valid_rate, test_rate = train_val_test_rate
    if split == "train":
        return 0, int(time_count * min(few_shot_ratio, train_rate))
    if split in {"validation", "valid", "val"}:
        return (
            int(time_count * (1 - valid_rate - test_rate)),
            int(time_count * (1 - test_rate)),
        )
    if split == "test":
        return int(time_count * (1 - test_rate)), time_count
    raise ValueError(f"unsupported forecasting split: {split!r}")


class _LazyFoundationEvaluationDataset(Dataset):
    """Shared indexing for one memory-mapped downstream dataset and task."""

    def __init__(
        self,
        dataset_root: str | Path,
        dataset_name: str,
        spatial_window: int,
        temporal_window: int,
        stride: int,
        train_val_test_rate: Sequence[float],
        include_topology: bool,
        topology_k: int,
        split: str = "test",
        few_shot_ratio: float = 1.0,
        spatial_rope_type: str = "index",
        wire_dim: int = 8,
        wire_cache_path: str | Path | None = None,
        topology_graph_mode: str = "auto",
        metis_context_mode: str = "core_halo",
        use_baseline_ratio: bool = False,
        k_days: int = 7,
        cache_path: str | Path | None = None,
    ) -> None:
        validate_ratio_options(use_baseline_ratio, k_days)
        self.use_baseline_ratio = use_baseline_ratio
        if temporal_window <= 0 or stride <= 0:
            raise ValueError("temporal window and stride must be positive")

        root = Path(dataset_root)
        cache_root = Path(cache_path) if cache_path else root / ".urbanfm_cache"
        values_path, calendar_path, time_count, node_count = _ensure_temporal_cache(
            root, dataset_name, cache_root
        )
        spatial_indices, spatial_masks, self.is_metis = load_spatial_partitions(
            root, dataset_name, spatial_window, node_count,
            metis_context_mode=metis_context_mode,
        )
        if self.is_metis and not include_topology:
            raise ValueError("METIS batches require the urbanfm_napl topology backbone")
        self.collate_fn = collate_metis if self.is_metis else None
        topology_contexts, self.spectral_positions = _partition_contexts(
            root, dataset_name, spatial_indices, self.is_metis, include_topology,
            spatial_rope_type, wire_dim, wire_cache_path,
            topology_k=topology_k, graph_mode=topology_graph_mode,
        )

        split_start, split_stop = _forecasting_split_bounds(
            time_count,
            train_val_test_rate,
            split,
            few_shot_ratio,
        )
        split_count = split_stop - split_start
        temporal_starts = _cached_window_starts(
            values_path,
            range(split_stop - 1 - temporal_window, split_start - 1, -stride),
            temporal_window,
            dataset_name,
        )
        window_count = len(temporal_starts)

        self.dataset_root = root
        self.dataset_name = dataset_name
        self.cache_root = cache_root
        self.values_path = str(values_path)
        self.ratio_history = BaselineRatioHistory(values_path, k_days) if use_baseline_ratio else None
        self.calendar_path = str(calendar_path)
        self.time_count = time_count
        self.node_count = node_count
        self.temporal_window = int(temporal_window)
        self.stride = int(stride)
        self.split = split
        self.split_start = split_start
        self.split_count = split_count
        self.window_count = window_count
        self.temporal_starts = temporal_starts
        self.spatial_indices = spatial_indices
        self.spatial_masks = spatial_masks
        self.topology_contexts = topology_contexts
        self._mapped_arrays: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def patch_count(self) -> int:
        return len(self.spatial_indices)

    def __len__(self) -> int:
        return self.window_count * self.patch_count

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_mapped_arrays"] = None
        return state

    def _arrays(self) -> tuple[np.ndarray, np.ndarray]:
        if self._mapped_arrays is None:
            self._mapped_arrays = (
                np.load(self.values_path, mmap_mode="r", allow_pickle=False),
                np.load(self.calendar_path, mmap_mode="r", allow_pickle=False),
            )
        return self._mapped_arrays

    def _locate(self, index: int) -> tuple[int, int, int]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        temporal_rank, patch_index = divmod(index, self.patch_count)
        start = self.temporal_starts[temporal_rank]
        return start, start + self.temporal_window, patch_index

    def _sample(self, start: int, stop: int, patch_index: int, *, excluded=None) -> torch.Tensor:
        values, calendar = self._arrays()
        nodes = self.spatial_indices[patch_index]
        value_window = torch.from_numpy(
            np.array(values[start:stop][:, nodes], copy=True)
        ).transpose(0, 1)
        calendar_window = torch.from_numpy(
            np.array(calendar[start:stop], copy=True)
        )
        sample = torch.cat(
            (
                value_window.unsqueeze(0),
                calendar_window[:, 0]
                .expand(len(nodes), -1)
                .unsqueeze(0),
                calendar_window[:, 1]
                .expand(len(nodes), -1)
                .unsqueeze(0),
            ),
            dim=0,
        )
        if self.ratio_history is not None:
            ratio = self.ratio_history(values, start, stop, nodes, excluded=excluded)
            sample = torch.cat((sample, torch.from_numpy(ratio)), dim=0)
        return sample

    def _spatial_mask(self, patch_index: int) -> torch.Tensor:
        return _spatial_mask(
            self.spatial_masks[patch_index], self.temporal_window
        )

    def _with_topology(self, values: tuple, patch_index: int):
        if self.topology_contexts is None:
            return values
        adjacency, structural_features = self.topology_contexts[patch_index]
        if self.is_metis:
            sample = {
                "x": values[0],
                "spatial_mask": values[-1],
                "adjacency": adjacency,
                "structural_features": structural_features,
            }
            if len(values) == 4:
                sample["target"] = values[1]
                sample["evaluation_mask"] = values[2]
            if self.spectral_positions is not None:
                sample["spectral_positions"] = self.spectral_positions[patch_index]
            return sample
        return values + (adjacency, structural_features)


class LazyFoundationForecastDataset(_LazyFoundationEvaluationDataset):
    """Construct downstream forecasting windows only when DataLoader requests them."""

    def __getitem__(self, index: int):
        start, stop, patch_index = self._locate(index)
        values = (
            self._sample(start, stop, patch_index),
            self._spatial_mask(patch_index),
        )
        return self._with_topology(values, patch_index)




__all__ = [
    "LazyFoundationForecastDataset",
    "LazyFoundationTrainDataset",
    "resolve_pretrain_sources",
]
