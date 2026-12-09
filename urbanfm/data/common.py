"""时间数据集共用的 IO 与特征构造。"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch


def load_pickle(path: str | Path) -> Any:
    """反序列化一个可信的项目数据文件。"""

    with Path(path).open("rb") as file:
        return pickle.load(file)


def temporal_features(frame) -> torch.Tensor:
    """构造 ``[T,N,3]`` 的数值、日内时间和星期特征。

    日内时间是一天中的相对位置，范围为 ``[0,1)``；星期特征将周一=0 到周日=6
    除以 7。两个时间特征都复制到所有节点，并拼接在观测值通道之后。
    """

    values = torch.tensor(frame.values).unsqueeze(-1)
    _, node_count, _ = values.shape
    time_of_day = np.tile(
        (
            frame.index.values
            - frame.index.values.astype("datetime64[D]")
        )
        / np.timedelta64(1, "D"),
        [1, node_count, 1],
    ).transpose((2, 1, 0))
    day_of_week = np.tile(
        frame.index.dayofweek, [1, node_count, 1]
    ).transpose((2, 1, 0)) / 7
    return torch.cat(
        [
            values,
            torch.tensor(time_of_day, dtype=torch.float32),
            torch.tensor(day_of_week, dtype=torch.float32),
        ],
        dim=-1,
    )


def dataset_file(dataset_root: str | Path, name: str, suffix: str) -> Path:
    """返回 ``<root>/<name>/<name>_<suffix>.pkl`` 路径。"""

    return Path(dataset_root) / name / f"{name}_{suffix}.pkl"


def partition_file(dataset_root: str | Path, name: str, kind: str, size: int) -> Path:
    """返回一个固定大小空间分区文件的路径。"""

    return Path(dataset_root) / name / f"{kind}_{size}.pkl"
