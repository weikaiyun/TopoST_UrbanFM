"""可跨运行设备和并行方式使用的模型检查点工具。"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """从普通模型、DataParallel 或 DDP 包装中取得底层模型。"""

    return model.module if hasattr(model, "module") else model


def extract_state_dict(checkpoint) -> Mapping[str, torch.Tensor]:
    """从常见检查点结构中提取并规范化 state dict。

    有些训练器直接保存参数映射，另一些则放在 ``state_dict``、
    ``model_state_dict`` 或 ``model`` 字段下；并行包装还会给参数名添加
    ``module.`` 前缀。统一处理这两类差异后，同一检查点即可在 CPU、单 GPU、
    DataParallel 和 DDP 之间迁移。
    """

    state = checkpoint
    if isinstance(state, Mapping):
        for key in ("state_dict", "model_state_dict", "model"):
            nested = state.get(key)
            if isinstance(nested, Mapping):
                state = nested
                break
    if not isinstance(state, Mapping):
        raise ValueError("checkpoint must contain a model state dictionary")
    return {
        key.removeprefix("module."): value
        for key, value in state.items()
    }


def save_model_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
) -> Path:
    """以可移植的纯权重格式原子写入模型检查点。

    保存底层模型而不是 DP/DDP 包装器，避免参数名带 ``module.`` 前缀。先写入
    同目录临时文件、成功后再替换目标文件，可防止进程中断留下半写入的检查点。
    """

    path = Path(checkpoint_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)
    try:
        torch.save(unwrap_model(model).state_dict(), temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def epoch_checkpoint_path(
    best_checkpoint_path: str | Path,
    epoch: int,
) -> Path:
    """根据最佳权重路径返回指定 epoch 的标准快照路径。"""

    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch <= 0:
        raise ValueError("epoch must be a positive integer")
    best_path = Path(best_checkpoint_path).expanduser().resolve()
    return best_path.parent / f"{best_path.stem}_epochs" / f"epoch_{epoch:03d}.pth"


def load_model_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
    device: torch.device,
) -> Path:
    """严格校验参数名称和形状后加载检查点。

    新版 PyTorch 使用 ``weights_only=True``，避免反序列化任意 Python 对象；
    回退分支支持尚无该参数的旧版本。严格加载会在模型结构漂移时立即失败，避免
    悄悄留下未初始化参数。
    """

    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {path}")
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # 兼容尚不支持 weights_only 参数的旧版 PyTorch。
        checkpoint = torch.load(path, map_location=device)
    try:
        state_dict = extract_state_dict(checkpoint)
    except ValueError as error:
        raise ValueError(f"{error}: {path}") from error
    unwrap_model(model).load_state_dict(state_dict, strict=True)
    return path


__all__ = [
    "epoch_checkpoint_path",
    "extract_state_dict",
    "load_model_checkpoint",
    "save_model_checkpoint",
    "unwrap_model",
]
