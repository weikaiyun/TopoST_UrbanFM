"""UrbanFM / NAPL 的 DataLoader 工厂。

数据预处理函数返回数组/列表及元数据；本模块作为边界，将这些值包装成 PyTorch
Dataset，应用批处理与采样策略，并提供 CLI 引擎实际需要的少量 loader。
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from urbanfm.data.foundation import (
    LazyFoundationForecastDataset,
    LazyFoundationTrainDataset,
)
from urbanfm.data.samplers import SizeBucketBatchSampler

FOUNDATION_FORECASTING_DEFAULTS = "all"
FOUNDATION_IMPUTATION_DEFAULTS = "all"




def _topology_options(args) -> dict[str, object]:
    """Enable patch topology metadata only for the NAPL foundation backbone."""

    enabled = args.model_name == "urbanfm_napl"
    options = {
        "include_topology": enabled,
        "topology_k": getattr(args, "topology_k", 4),
    }
    if getattr(args, "use_baseline_ratio", False):
        options.update(use_baseline_ratio=True, k_days=getattr(args, "k_days", 7))
    context_mode = getattr(args, "metis_context_mode", None) or "core_halo"
    if context_mode not in {"core_halo", "core"}:
        raise ValueError("metis_context_mode must be core_halo or core")
    if context_mode == "core":
        if not enabled:
            raise ValueError("core requires the NAPL backbone")
        options["metis_context_mode"] = context_mode
    graph_mode = getattr(args, "topology_graph_mode", None) or "auto"
    if graph_mode not in {"auto", "local_knn"}:
        raise ValueError("topology_graph_mode must be auto or local_knn")
    if graph_mode != "auto":
        if not enabled:
            raise ValueError("local_knn requires the NAPL backbone")
        options["topology_graph_mode"] = graph_mode
    rope_type = getattr(args, "spatial_rope_type", None) or "index"
    if rope_type not in {"index", "wire", "none"}:
        raise ValueError("spatial_rope_type must be index, wire, or none")
    if rope_type == "wire":
        if not enabled:
            raise ValueError("WIRE currently requires the NAPL backbone")
        options.update(
            spatial_rope_type=rope_type,
            wire_dim=getattr(args, "wire_dim", 8),
            wire_cache_path=getattr(args, "wire_cache_path", None),
        )
    return options


def resolve_dataset_names(spec, dataset_root, defaults) -> list[str]:
    """解析显式列表、逗号分隔字符串或 ``all`` 选择。

    显式选择会保留用户给定顺序；``all`` 会排序，以确保评估和报告顺序确定。每个
    解析出的名称都必须对应目录，使拼写错误在昂贵的模型初始化之前就能暴露。
    """

    selection = defaults if spec is None else spec
    root = Path(dataset_root)
    if isinstance(selection, (list, tuple)):
        names = list(selection)
    elif selection.strip().lower() == "all":
        names = sorted(
            path.name
            for path in root.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        )
    else:
        names = [name.strip() for name in selection.split(",") if name.strip()]
    if not names:
        raise ValueError("at least one evaluation dataset must be selected")
    missing = [name for name in names if not (root / name).is_dir()]
    if missing:
        raise FileNotFoundError(
            "evaluation dataset directories do not exist: " + ", ".join(missing)
        )
    return names


class _LazyLoaderMapping(Mapping[str, DataLoader]):
    """Build one evaluation loader at a time while preserving mapping callers."""

    def __init__(
        self,
        specs: Mapping[str, tuple],
        factory: Callable[[tuple], DataLoader],
    ):
        self._specs = dict(specs)
        self._factory = factory

    def __getitem__(self, key: str) -> DataLoader:
        try:
            spec = self._specs[key]
        except KeyError:
            raise KeyError(key) from None
        return self._factory(spec)

    def __iter__(self) -> Iterator[str]:
        return iter(self._specs)

    def __len__(self) -> int:
        return len(self._specs)


def _evaluation_loader(dataset, args) -> DataLoader:
    options = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "pin_memory": args.pin_memory,
        "num_workers": args.num_workers,
    }
    if getattr(dataset, "collate_fn", None) is not None:
        options["collate_fn"] = dataset.collate_fn
    if args.num_workers > 0:
        options["prefetch_factor"] = getattr(args, "prefetch_factor", 2)
    return DataLoader(dataset, **options)




class FoundationDataModule:
    """根据一个运行配置命名空间构造全部基础模型 loader。

    除 ``args`` 外本对象有意不保存状态。数据按需准备：零样本预测运行不会加载
    预训练数据或插补数据。
    """

    def __init__(self, args):
        """保存 loader 工厂使用的合并后配置命名空间。"""

        self.args = args

    def pretrain_loader(self) -> DataLoader:
        """构造带打乱的预训练 loader，并支持 DDP 数据分片。

        DDP 下由 ``DistributedSampler`` 负责打乱；同时传入 ``shuffle`` 不仅非法，
        也会改变样本顺序，因此只有不存在 sampler 时才启用 ``shuffle``。
        """

        args = self.args
        dataset = LazyFoundationTrainDataset(
            args.pretrain_data_path,
            args.spatial_window,
            args.pretrain_temporal_window,
            args.pretrain_stride,
            args.scaling_ratio,
            cache_path=getattr(args, "pretrain_cache_path", None),
            exclude_datasets=getattr(args, "pretrain_exclude_datasets", None),
            **_topology_options(args),
        )
        logger = getattr(args, "logger", None)
        if logger is not None:
            logger.info(
                "Pretraining dataset selection (%d sources, %d samples): %s",
                len(dataset.sources), len(dataset),
                ", ".join(source.name for source in dataset.sources),
            )
            logger.info(
                "Pretraining excluded datasets: %s",
                getattr(args, "pretrain_exclude_datasets", None),
            )
        pool_batches = getattr(args, "pretrain_bucket_pool_batches", None)
        pool_batches = 0 if pool_batches is None else pool_batches
        if not isinstance(pool_batches, int) or isinstance(pool_batches, bool) or pool_batches < 0:
            raise ValueError("pretrain_bucket_pool_batches must be a nonnegative integer")
        bucketed = bool(pool_batches and getattr(dataset, "is_metis", False))
        seed = getattr(args, "seed", 0)
        if bucketed:
            sampler = (
                DistributedSampler(dataset, seed=seed)
                if args.distributed
                else DistributedSampler(dataset, num_replicas=1, rank=0, seed=seed)
            )
        else:
            sampler = DistributedSampler(dataset) if args.distributed else None
        loader_options = {
            "pin_memory": args.pin_memory,
            "num_workers": args.num_workers,
        }
        if bucketed:
            loader_options["batch_sampler"] = SizeBucketBatchSampler(
                sampler, dataset.spatial_node_counts, args.batch_size, pool_batches, seed
            )
            logger = getattr(args, "logger", None)
            if logger is not None:
                logger.info(
                    "METIS size bucketing: %d batches per pool, batch size %d, seed %d",
                    pool_batches, args.batch_size, seed,
                )
        else:
            loader_options.update(
                batch_size=args.batch_size, sampler=sampler, shuffle=sampler is None
            )
        if getattr(dataset, "collate_fn", None) is not None:
            loader_options["collate_fn"] = dataset.collate_fn
        if args.num_workers > 0:
            loader_options["prefetch_factor"] = getattr(args, "prefetch_factor", 2)
        return DataLoader(
            dataset,
            **loader_options,
        )

    def forecasting_test_loaders(self) -> Mapping[str, DataLoader]:
        """返回按访问即时创建的确定性预测 loader 映射。"""

        args = self.args
        topology_options = _topology_options(args)

        dataset_names = resolve_dataset_names(
            args.forecasting_datasets,
            args.downstream_forecasting_data_path,
            FOUNDATION_FORECASTING_DEFAULTS,
        )
        specs = {
            f"{name}_{'short_term_forecasting' if window == 24 else 'long_term_forecasting'}": (
                name,
                window,
            )
            for name in dataset_names
            for window in args.downstream_forecasting_temporal_window
        }
        unsupported = [
            window
            for window in args.downstream_forecasting_temporal_window
            if window not in (24, 48)
        ]
        if unsupported:
            raise ValueError(
                "foundation forecasting supports temporal windows 24 and 48; "
                f"received {unsupported[0]}"
            )

        def build(spec: tuple) -> DataLoader:
            name, window = spec
            dataset = LazyFoundationForecastDataset(
                args.downstream_forecasting_data_path,
                name,
                args.spatial_window,
                window,
                args.downstream_forecasting_stride,
                args.train_val_test_ratio,
                cache_path=getattr(args, "evaluation_cache_path", None),
                **topology_options,
            )
            return _evaluation_loader(dataset, args)

        return _LazyLoaderMapping(specs, build)


