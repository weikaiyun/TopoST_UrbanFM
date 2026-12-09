"""Bucket samples by spatial node count."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import islice

import numpy as np
import torch
from torch.utils.data import BatchSampler, Sampler


class SizeBucketBatchSampler(BatchSampler):
    """Sort each random pool by node count, then shuffle its batches.

    The wrapped sampler owns sample coverage and DDP sharding. Only a pool of
    ``pool_batches * batch_size`` indices is buffered here. Keep the final short
    batch and any repeats introduced by DistributedSampler to equalize ranks.
    """

    def __init__(
        self,
        sampler: Sampler[int],
        node_counts: Callable[[Sequence[int]], np.ndarray],
        batch_size: int,
        pool_batches: int = 50,
        seed: int = 0,
    ):
        super().__init__(sampler, batch_size, drop_last=False)
        if not isinstance(pool_batches, int) or isinstance(pool_batches, bool) or pool_batches < 1:
            raise ValueError("pool_batches must be a positive integer")
        self.node_counts = node_counts
        self.pool_batches = pool_batches
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        if hasattr(self.sampler, "set_epoch"):
            self.sampler.set_epoch(epoch)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = iter(self.sampler)
        pool_size = self.pool_batches * self.batch_size
        while pool := list(islice(indices, pool_size)):
            # Stable sorting preserves shuffled order among equal-sized samples.
            order = np.argsort(self.node_counts(pool), kind="stable")
            sorted_pool = np.asarray(pool, dtype=np.int64)[order]
            batches = [
                sorted_pool[start : start + self.batch_size].tolist()
                for start in range(0, len(pool), self.batch_size)
            ]
            for batch_index in torch.randperm(len(batches), generator=generator).tolist():
                yield batches[batch_index]
