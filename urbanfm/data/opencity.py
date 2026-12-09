"""Memory-mapped OpenCity observations and native day-ahead batches."""

from __future__ import annotations

import bisect
import json
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, Sampler

from urbanfm.data.loaders import (
    _LazyLoaderMapping, _evaluation_loader,
    resolve_dataset_names,
)
from urbanfm.data.opencity_protocol import SCHEMA_VERSION, split_bounds


class OpenCityDataset(Dataset):
    """One sample is one spatial patch over two consecutive native days.

    Windows stay entirely inside their chronological split, including the final
    complete window. Spatial fill slots remain input context but never own loss
    or metric targets. No values are resampled, clipped or imputed here.
    """

    def __init__(self, root, names, *, split="train", few_shot_ratio=1., spatial_window=16):
        self.root = Path(root)
        self.sources = []
        self.lengths = []
        self._arrays = {}
        manifest = json.loads((self.root / "manifest.json").read_text())
        if (manifest.get("schema_version") != SCHEMA_VERSION
                or manifest.get("protocol") != "urbanfm_opencity_native_day"):
            raise ValueError("prepare OpenCity pools with python -m scripts.prepare_opencity first")
        for name in names:
            if name not in manifest["datasets"]:
                raise ValueError(f"{name} is absent from the prepared pool manifest")
            folder = self.root / name
            meta = json.loads((folder / "metadata.json").read_text())
            if (meta["schema_version"] != SCHEMA_VERSION
                    or meta["spatial_window"] != spatial_window):
                raise ValueError(f"{name}: incompatible prepared data schema/patch size")
            if meta["interpolation"] or meta["resampling"] or meta["clipping"]:
                raise ValueError(f"{name}: native observations are required")
            history = meta["history_steps"]
            if history != meta["forecast_steps"] or history * meta["interval_minutes"] != 1440:
                raise ValueError(f"{name}: expected one native day in and one day out")
            start, stop = split_bounds(meta["selected_shape"][0], meta["split_ratios"],
                                       split, few_shot_ratio)
            windows = stop - start - 2 * history + 1
            if windows <= 0:
                raise ValueError(f"{name}/{split}: no complete day-ahead windows")
            indices = np.load(folder / "indices.npy", allow_pickle=False)
            scores = np.load(folder / "score_nodes.npy", allow_pickle=False)
            nodes = meta["selected_shape"][1]
            if (indices.shape != (meta["patches"], spatial_window)
                    or scores.shape != indices.shape or scores.dtype != np.bool_
                    or (indices < 0).any() or (indices >= nodes).any()
                    or not np.array_equal(np.sort(indices[scores]), np.arange(nodes))):
                raise ValueError(f"{name}: spatial ownership is invalid")
            self.sources.append(dict(name=name, start=start, stop=stop, windows=windows,
                                     history=history, indices=indices, scores=scores, meta=meta))
            self.lengths.append(windows * len(indices))
        if not self.sources:
            raise ValueError("at least one source is required")
        self.ends = np.cumsum(self.lengths).tolist()

    def __len__(self):
        return self.ends[-1]

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_arrays"] = {}  # Reopen mmap files in spawned workers.
        return state

    def _open(self, source_index):
        if source_index not in self._arrays:
            source = self.sources[source_index]
            folder = self.root / source["name"]
            arrays = tuple(np.load(folder / filename, mmap_mode="r", allow_pickle=False)
                           for filename in ("values.npy", "observed.npy", "calendar.npy"))
            values, observed, calendar = arrays
            if (list(values.shape) != source["meta"]["selected_shape"]
                    or observed.shape != values.shape or observed.dtype != np.bool_
                    or calendar.shape != (len(values), 2)):
                raise ValueError(f"{folder}: prepared array shape/dtype mismatch")
            self._arrays[source_index] = arrays
        return self._arrays[source_index]

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        source_index = bisect.bisect_right(self.ends, index)
        source = self.sources[source_index]
        local = index - (self.ends[source_index - 1] if source_index else 0)
        window, patch = divmod(local, len(source["indices"]))
        start = source["start"] + window
        stop = start + source["history"] * 2
        nodes = source["indices"][patch]
        values, observed, calendar = self._open(source_index)
        x = np.empty((3, len(nodes), stop - start), dtype=np.float32)
        x[0] = values[start:stop, nodes].T
        x[1:] = calendar[start:stop].T[:, None, :]
        return {"x": torch.from_numpy(x),
                "observed": torch.from_numpy(observed[start:stop, nodes].T.copy())[None],
                "score_nodes": torch.from_numpy(source["scores"][patch].copy())}


class NativeDayBatchSampler(Sampler):
    """Shuffle within and between sources without mixing their native lengths.

    Distributed training assigns entire batches to ranks and repeats at most
    world_size-1 batches to give every rank the same number of backward calls.
    Evaluation uses ordinary sequential loaders and never repeats tail batches.
    """

    def __init__(self, lengths, batch_size, *, seed=12, rank=0, world_size=1):
        if batch_size < 1 or world_size < 1 or not 0 <= rank < world_size:
            raise ValueError("invalid batch size or distributed rank")
        self.lengths = tuple(int(length) for length in lengths)
        if not self.lengths or min(self.lengths) < 1:
            raise ValueError("sources must contain samples")
        self.batch_size, self.seed = batch_size, seed
        self.rank, self.world_size, self.epoch = rank, world_size, 0
        self.batch_ends = np.cumsum([(n + batch_size - 1) // batch_size for n in self.lengths])
        self.offsets = np.cumsum([0, *self.lengths[:-1]])

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return (int(self.batch_ends[-1]) + self.world_size - 1) // self.world_size

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        permutations = [rng.permutation(n) for n in self.lengths]
        batches = rng.permutation(int(self.batch_ends[-1]))
        for step in range(self.rank, len(self) * self.world_size, self.world_size):
            batch = int(batches[step % len(batches)])
            source = int(np.searchsorted(self.batch_ends, batch, side="right"))
            local_batch = batch - (int(self.batch_ends[source - 1]) if source else 0)
            start = local_batch * self.batch_size
            yield (permutations[source][start:start + self.batch_size]
                   + self.offsets[source]).tolist()


class OpenCityDataModule:
    """The CLI-compatible data module for prepared OpenCity pools."""

    def __init__(self, args):
        self.args = args
        if args.model_name != "STFormer":
            raise ValueError("the OpenCity protocol currently uses the original UrbanFM STFormer")
        if getattr(args, "scaling_ratio", 1.) != 1.:
            raise ValueError("OpenCity uses all selected native observations; scaling_ratio must be 1")
        if args.mask_ratio != .5:
            raise ValueError("day-ahead forecasting requires mask_ratio=0.5")
        for field in ("history_days", "forecast_days", "pretrain_stride", "downstream_forecasting_stride"):
            if getattr(args, field, 1) != 1:
                raise ValueError(f"OpenCity native-day protocol requires {field}=1")
        if getattr(args, "criterion_name", "masked_mae") != "masked_mae":
            raise ValueError("OpenCity native-day protocol uses masked_mae")

    def _dataset(self, root, names, **kwargs):
        return OpenCityDataset(root, names, spatial_window=self.args.spatial_window, **kwargs)

    def _training_loader(self, dataset):
        args = self.args
        distributed = dist.is_available() and dist.is_initialized()
        sampler = NativeDayBatchSampler(
            dataset.lengths, args.batch_size, seed=args.seed,
            rank=dist.get_rank() if distributed else 0,
            world_size=dist.get_world_size() if distributed else 1)
        options = dict(batch_sampler=sampler, num_workers=args.num_workers,
                       pin_memory=args.pin_memory)
        if args.num_workers > 0:
            options["prefetch_factor"] = args.prefetch_factor
        return DataLoader(dataset, **options)

    def pretrain_loader(self):
        root = Path(self.args.pretrain_data_path)
        manifest = json.loads((root / "manifest.json").read_text())
        if manifest["pool"] != "pretrain":
            raise ValueError("pretraining must use the pretrain pool")
        names = manifest["datasets"]
        excluded = getattr(self.args, "pretrain_exclude_datasets", None) or []
        if isinstance(excluded, str):
            excluded = [name.strip() for name in excluded.split(",") if name.strip()]
        if set(excluded) - set(names):
            raise ValueError("unknown excluded OpenCity source")
        return self._training_loader(self._dataset(root, [n for n in names if n not in excluded]))

    def _eval_specs(self):
        root = self.args.downstream_forecasting_data_path
        manifest = json.loads((Path(root) / "manifest.json").read_text())
        if manifest["pool"] != "eval":
            raise ValueError("forecasting evaluation must use the eval pool")
        names = resolve_dataset_names(self.args.forecasting_datasets, root, "all")
        return {name: (name,) for name in names}

    def forecasting_test_loaders(self):
        return _LazyLoaderMapping(self._eval_specs(), lambda spec: _evaluation_loader(
            self._dataset(self.args.downstream_forecasting_data_path, spec, split="test"), self.args))


