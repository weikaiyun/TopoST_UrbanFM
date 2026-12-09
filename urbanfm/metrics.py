"""神经预测模型使用的掩码张量指标。

每个函数都返回标量 Torch 张量，并忽略等于 ``null_val`` 的目标（默认为 NaN）。
MAE/MSE/MAPE 会用掩码均值归一化二值掩码，因此最终对完整张量求普通均值，等价于
只对有效元素求平均，同时无需改变原张量形状。
"""

from __future__ import annotations

import numpy as np
import torch


def masked_mae(
    prediction: torch.Tensor,
    target: torch.Tensor,
    null_val: float = np.nan,
) -> torch.Tensor:
    """计算非空目标上的平均绝对误差。"""

    if np.isnan(null_val):
        mask = ~torch.isnan(target)
    else:
        mask = ~torch.isclose(
            target,
            torch.tensor(null_val).expand_as(target).to(target.device),
            atol=5e-5,
            rtol=0.0,
        )
    mask = mask.float()
    mask /= torch.mean(mask)
    mask = torch.nan_to_num(mask)
    loss = torch.abs(prediction - target) * mask
    return torch.mean(torch.nan_to_num(loss))


def masked_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    null_val: float = np.nan,
) -> torch.Tensor:
    """计算非空目标上的均方误差。"""

    if np.isnan(null_val):
        mask = ~torch.isnan(target)
    else:
        mask = ~torch.isclose(
            target,
            torch.tensor(null_val).to(target.device),
            atol=5e-5,
        )
    mask = mask.float()
    mask /= torch.mean(mask)
    mask = torch.nan_to_num(mask)
    loss = (prediction - target) ** 2
    loss *= mask
    return torch.mean(torch.nan_to_num(loss))


def masked_rmse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    null_val: float = np.nan,
) -> torch.Tensor:
    """计算 :func:`masked_mse` 的平方根。"""

    return torch.sqrt(masked_mse(prediction, target, null_val))


def masked_mape(
    prediction: torch.Tensor,
    target: torch.Tensor,
    null_val: float = np.nan,
) -> torch.Tensor:
    """计算有效且不接近零的目标上的平均绝对百分比误差。

    绝对容差 ``1`` 属于已发布指标协议：排除接近零的目标，避免不稳定除法主导结果。
    """

    zero_mask = ~torch.isclose(
        target, torch.tensor(0.0).to(target.device), atol=1
    )
    if np.isnan(null_val):
        null_mask = ~torch.isnan(target)
    else:
        null_mask = ~torch.isclose(
            target,
            torch.tensor(null_val).to(target.device),
            atol=5e-5,
        )
    mask = (zero_mask & null_mask).float()
    mask /= torch.mean(mask)
    mask = torch.nan_to_num(mask)
    loss = torch.abs((prediction - target) / target) * mask
    return torch.mean(torch.nan_to_num(loss))


def masked_mre(
    prediction: torch.Tensor,
    target: torch.Tensor,
    null_val: float = np.nan,
) -> torch.Tensor:
    """计算绝对误差总和与有效目标值总和之比。"""

    zero_mask = ~torch.isclose(
        target, torch.tensor(0.0).to(target.device), atol=1
    )
    if np.isnan(null_val):
        null_mask = ~torch.isnan(target)
    else:
        null_mask = ~torch.isclose(
            target,
            torch.tensor(null_val).to(target.device),
            atol=5e-5,
        )
    mask = (zero_mask & null_mask).float()
    total_error = (torch.abs(prediction - target) * mask).sum()
    total_target = (target * mask).sum()
    return total_error / (total_target + 1e-8)


__all__ = [
    "masked_mae",
    "masked_mape",
    "masked_mre",
    "masked_mse",
    "masked_rmse",
]
