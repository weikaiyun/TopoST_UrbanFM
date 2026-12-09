"""模型、优化器、调度器、损失与指标注册表。

JSON 文件用字符串标识组件。本模块是唯一转换边界：把字符串转换成 Python 类或
可调用对象，并把合并后的 ``argparse.Namespace`` 转换成显式模型构造参数。模型
模块采用延迟导入，保留训练入口的模型加载时机。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from functools import lru_cache
from importlib import import_module

import torch.nn as nn
import torch.optim as optim

from urbanfm.metrics import (
    masked_mae,
    masked_mape,
    masked_mre,
    masked_mse,
    masked_rmse,
)


MODEL_IMPORT_PATHS: dict[str, tuple[str, str]] = {
    # 值为（模块路径，类名）。保留字符串形式，可以把重量级/可选导入推迟到
    # 真正请求某个具体模型时。
    "STFormer": ("urbanfm.models.stformer", "STFormer"),
    "urbanfm_napl": (
        "urbanfm.models.urbanfm_napl",
        "UrbanFMNAPL",
    ),
}


@lru_cache(maxsize=None)
def _load_model_class(model_name: str) -> type[nn.Module]:
    """导入一个已注册模型类，并缓存供后续调用复用。"""

    try:
        module_name, class_name = MODEL_IMPORT_PATHS[model_name]
    except KeyError as error:
        raise ValueError(f"Model {model_name} not found in MODEL_REGISTRY.") from error
    return getattr(import_module(module_name), class_name)


class LazyModelRegistry(Mapping[str, type[nn.Module]]):
    """访问元素时才触发模型导入的只读映射。

    实现 ``Mapping`` 后，可以方便地做成员检查和遍历，同时无需提前构造包含全部
    已导入模型类的字典。
    """

    def __getitem__(self, model_name: str) -> type[nn.Module]:
        """根据配置名称解析一个模型类。"""

        return _load_model_class(model_name)

    def __iter__(self) -> Iterator[str]:
        """遍历已注册名称，但不导入对应模块。"""

        return iter(MODEL_IMPORT_PATHS)

    def __len__(self) -> int:
        """返回已注册模型族的数量。"""

        return len(MODEL_IMPORT_PATHS)


MODEL_REGISTRY = LazyModelRegistry()


MODEL_PARAMETER_NAMES: dict[str, tuple[str, ...]] = {
    # 元组顺序对应各构造器的参数创建顺序；这会影响固定种子初始化，因此与
    # 可复现性相关。
    "STFormer": (
        "d_model_spatial", "n_heads_spatial", "num_layers_spatial",
        "d_model_temporal", "n_heads_temporal", "num_layers_temporal", "dropout",
    ),
    "urbanfm_napl": (
        "d_model_spatial", "n_heads_spatial", "num_layers_spatial",
        "d_model_temporal", "n_heads_temporal", "num_layers_temporal", "dropout",
        "topology_feature_dim", "topology_hidden_dim", "topology_out_dim",
        "topology_dropout", "napl_dim",
    ),
}


def _named_parameters(args, names: tuple[str, ...]) -> dict[str, object]:
    """按声明顺序复制配置属性子集。"""

    return {name: getattr(args, name) for name in names}


def get_model_params(model_name: str, args) -> dict[str, object]:
    """严格返回 ``model_name`` 声明的构造关键字参数。

    配置缺少属性时有意抛出 ``AttributeError``，让不完整 JSON 在启动阶段暴露，
    避免模型意外使用隐式默认值继续运行。
    """

    try:
        names = MODEL_PARAMETER_NAMES[model_name]
    except KeyError as error:
        raise ValueError(f"Parameters for model {model_name} not defined.") from error
    parameters = _named_parameters(args, names)
    if getattr(args, "calendar_embedding", False):
        parameters["calendar_embedding"] = True
    if model_name == "urbanfm_napl":
        parameters.update(
            use_baseline_ratio=getattr(args, "use_baseline_ratio", False),
            topology_num_layers=getattr(args, "topology_num_layers", 3),
            spatial_napl=getattr(args, "spatial_napl", False),
            spatial_bias=getattr(args, "spatial_bias", True),
            spatial_rope_type=getattr(args, "spatial_rope_type", "index"),
            wire_dim=getattr(args, "wire_dim", 8),
        )
    return parameters


def load_model(model_name: str, args) -> nn.Module:
    """根据运行配置命名空间实例化一个已注册神经模型。"""

    model_class = _load_model_class(model_name)
    return model_class(**get_model_params(model_name, args))


OPTIMIZER_REGISTRY: dict[str, Callable[..., optim.Optimizer]] = {
    "Adam": optim.Adam,
    "SGD": optim.SGD,
    "AdamW": optim.AdamW,
}


def load_optimizer(
    model: nn.Module,
    optimizer_name: str,
    learning_rate: float,
    weight_decay: float = 0,
) -> optim.Optimizer:
    """为模型全部参数构造配置指定的优化器。

    SGD 使用已发布的固定动量 ``0.9``；Adam/AdamW 除学习率和权重衰减外，使用
    PyTorch 默认设置。
    """

    try:
        optimizer_class = OPTIMIZER_REGISTRY[optimizer_name]
    except KeyError as error:
        raise ValueError(f"Optimizer {optimizer_name} not supported.") from error
    kwargs = {"lr": learning_rate, "weight_decay": weight_decay}
    if optimizer_name == "SGD":
        kwargs["momentum"] = 0.9
    return optimizer_class(model.parameters(), **kwargs)


def load_scheduler(optimizer: optim.Optimizer, scheduler_name: str, args):
    """构造受支持的调度器；未启用时返回 ``None``。

    只有选中的分支会读取调度器专属超参数，因此无关配置文件不必定义这些字段。
    """

    if scheduler_name == "StepLR":
        return optim.lr_scheduler.StepLR(
            optimizer, step_size=args.step_size, gamma=args.gamma
        )
    if scheduler_name == "CosineAnnealingLR":
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.T_max)
    if scheduler_name == "ReduceLROnPlateau":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=args.factor, patience=args.patience
        )
    return None


CRITERION_REGISTRY: dict[str, Callable] = {
    "masked_mse": masked_mse,
    "masked_mae": masked_mae,
    "MSELoss": nn.MSELoss,
    "CrossEntropyLoss": nn.CrossEntropyLoss,
    "L1Loss": nn.L1Loss,
}


def load_criterion(criterion_name: str):
    """解析损失名称；必要时实例化 ``nn.Module`` 类。"""

    try:
        criterion = CRITERION_REGISTRY[criterion_name]
    except KeyError as error:
        raise ValueError(f"Criterion {criterion_name} not supported.") from error
    return criterion() if isinstance(criterion, type) else criterion


METRIC_REGISTRY: dict[str, Callable] = {
    "masked_mae": masked_mae,
    "masked_rmse": masked_rmse,
    "masked_mape": masked_mape,
    "masked_mre": masked_mre,
}


def load_metrics(metric_names: Iterable[str]) -> list[Callable]:
    """按配置顺序解析指标，以保持稳定的日志顺序。"""

    metrics = []
    for name in metric_names:
        try:
            metrics.append(METRIC_REGISTRY[name])
        except KeyError as error:
            raise ValueError(f"Metric {name} not supported.") from error
    return metrics
