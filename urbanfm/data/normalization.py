"""训练与评估流水线共享的 UrbanFM 实例归一化。"""

from __future__ import annotations

import torch


def full_window_instance_normalize(
    x: torch.Tensor,
    eps: float = 1e-5,
    *,
    valid_mask: torch.Tensor | None = None,
    available_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """恢复原始 UrbanFM 的完整 ``N x T`` 窗口归一化。

    每个样本、每个通道使用完整窗口的均值和样本标准差，包括随后隐藏的目标。
    ``valid_mask[B,N]`` 仅排除 METIS 人工 padding，真实 halo 仍参与统计。
    保留原始 mean/std 运算和输入 dtype；返回流量通道统计量供反归一化使用。
    OpenCity 的 ``available_mask`` 标记原始观测是否存在，包含历史和未来，
    不用于隐藏预测目标；原始缺失值通过 masked 分支排除。
    """

    if x.ndim != 4:
        raise ValueError(f"x must have shape [B, C, N, T], got {tuple(x.shape)}")

    if available_mask is not None:
        available = available_mask.to(device=x.device, dtype=torch.bool) & torch.isfinite(x)
        if not available.all():
            return masked_instance_normalize(x, available, eps, valid_mask=valid_mask)

    if valid_mask is not None:
        if valid_mask.shape != (x.shape[0], x.shape[2]):
            raise ValueError("valid_mask must have shape [B,N]")
        valid = valid_mask.to(device=x.device, dtype=torch.bool)[:, None, :, None]
        count = valid.sum(dim=(2, 3), keepdim=True) * x.shape[3]
        if (count < 2).any():
            raise ValueError("normalization requires at least two real node/time observations")
        # Match the pre-fix METIS path, including rounding before adding eps.
        accumulation = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        values = x.to(accumulation).masked_fill(~valid, 0)
        mean = values.sum(dim=(2, 3), keepdim=True) / count
        centered = (values - mean).masked_fill(~valid, 0)
        variance = centered.square().sum(dim=(2, 3), keepdim=True) / (count - 1)
        means = mean.to(x.dtype)
        stds = variance.sqrt().to(x.dtype) + eps
        normalized = ((x - means) / stds).masked_fill(~valid, 0)
        return normalized, means[:, :1], stds[:, :1]

    means = x.mean(dim=(2, 3), keepdim=True)
    stds = x.std(dim=(2, 3), keepdim=True) + eps
    normalized = (x - means) / stds
    return normalized, means[:, :1], stds[:, :1]


def calendar_instance_normalize(
    x: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
    available_mask: torch.Tensor | None = None,
    flow_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize observations only, carrying unscaled calendars in float32.

    Observation statistics retain the existing full-window protocol. Keeping
    calendar fractions outside the bfloat16 conversion preserves all 288 slots.
    The three-channel container is retained for the model and loader interface.
    """
    if x.ndim != 4 or x.shape[1] != 3 or x.dtype not in (torch.float32, torch.float64):
        raise ValueError("calendar normalization requires [B,3,N,T] float32/float64 inputs")
    flow, means, stds = full_window_instance_normalize(
        x[:, :1].to(flow_dtype), valid_mask=valid_mask, available_mask=available_mask
    )
    calendar = x[:, 1:].float()
    if valid_mask is not None:
        calendar = calendar.masked_fill(~valid_mask[:, None, :, None].to(x.device).bool(), 0)
    return torch.cat((flow.float(), calendar), dim=1), means, stds


def baseline_ratio_instance_normalize(
    x: torch.Tensor,
    *,
    calendar_embedding: bool = False,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep ratios unscaled; normalize the original three channels as before."""
    if x.ndim != 4 or x.shape[1] != 4:
        raise ValueError("baseline ratio normalization requires [B,4,N,T] inputs")
    normalize = calendar_instance_normalize if calendar_embedding else full_window_instance_normalize
    original, means, stds = normalize(x[:, :3], valid_mask=valid_mask)
    ratio = x[:, 3:4]
    if valid_mask is not None:
        ratio = ratio.masked_fill(~valid_mask[:, None, :, None].to(x.device).bool(), 0)
    return torch.cat((original, ratio), dim=1), means, stds


def masked_instance_normalize(
    x: torch.Tensor,
    observed_mask: torch.Tensor | None = None,
    eps: float = 1e-5,
    *,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """逐样本、逐通道，仅在指定的可用 ``N x T`` 位置上归一化。

    ``observed_mask`` 中 True 表示可见，形状须可广播到 ``x``；省略时所有有限值
    均视为可见。``valid_mask[B,N]`` 额外排除人工 padding。隐藏位置和非有限值
    不参与均值或样本标准差，归一化后填零；真实零值照常参与统计。
    无可见值时使用均值 0、尺度 1；仅一个可见值时使用该值作为均值、尺度 1。
    输出保持输入 dtype，返回的统计量仅含流量通道，供预测反归一化使用。
    """

    if x.ndim != 4:
        raise ValueError(f"x must have shape [B, C, N, T], got {tuple(x.shape)}")

    observed = torch.isfinite(x)
    if observed_mask is not None:
        try:
            observed = observed & torch.broadcast_to(
                observed_mask.to(device=x.device, dtype=torch.bool), x.shape
            )
        except RuntimeError as error:
            raise ValueError("observed_mask must be broadcastable to [B,C,N,T]") from error
    if valid_mask is not None:
        if valid_mask.shape != (x.shape[0], x.shape[2]):
            raise ValueError("valid_mask must have shape [B,N]")
        valid = valid_mask.to(device=x.device, dtype=torch.bool)[:, None, :, None]
        observed = observed & valid

    # Remove unavailable values before arithmetic: multiplying NaN/Inf by zero
    # would still contaminate the statistics. Accumulate low-precision data in fp32.
    accumulation = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
    values = x.to(accumulation).masked_fill(~observed, 0)
    count = observed.sum(dim=(2, 3), keepdim=True)
    mean = values.sum(dim=(2, 3), keepdim=True) / count.clamp_min(1)
    centered = (values - mean).masked_fill(~observed, 0)
    variance = centered.square().sum(dim=(2, 3), keepdim=True) / (count - 1).clamp_min(1)
    means = mean.to(x.dtype)
    stds = torch.where(count > 1, variance.sqrt().to(x.dtype) + eps, torch.ones_like(means))
    normalized = ((x.masked_fill(~observed, 0) - means) / stds).masked_fill(~observed, 0)
    return normalized, means[:, :1], stds[:, :1]


__all__ = [
    "baseline_ratio_instance_normalize", "calendar_instance_normalize",
    "full_window_instance_normalize", "masked_instance_normalize"
]
