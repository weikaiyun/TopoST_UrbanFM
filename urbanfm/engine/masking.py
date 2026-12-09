"""掩码与实例归一化基础操作。

掩码张量始终为 ``[B, 1, N, T]``，其中 ``True`` 表示对模型隐藏。默认广播到
全部通道；calendar_embedding 模式遮挡观测值及可选 Ratio，保留已知日历协变量。
"""

from __future__ import annotations

import random
from typing import Literal

import torch

from urbanfm.data.normalization import (
    baseline_ratio_instance_normalize,
    calendar_instance_normalize,
    full_window_instance_normalize,
)

MaskStrategy = Literal["random_point", "random_node", "random_time", "right_half"]
MASK_STRATEGIES: tuple[MaskStrategy, ...] = (
    "random_point",
    "random_node",
    "random_time",
    "right_half",
)


def choose_mask_strategy() -> MaskStrategy:
    """使用由 ``seed_everything`` 设定种子的 Python RNG 选择策略。"""

    return random.choice(MASK_STRATEGIES)


def _lowest_score_mask(scores: torch.Tensor, count: int) -> torch.Tensor:
    """在每个批次行中精确标记随机分数最小的 ``count`` 个位置。

    ``kthvalue`` 保留已发布实现的随机数消耗和选择行为。随机分数实际为连续值，
    因而阈值处出现并列的概率极低。
    """

    if count <= 0:
        return torch.zeros_like(scores, dtype=torch.bool)
    if count >= scores.shape[-1]:
        return torch.ones_like(scores, dtype=torch.bool)
    threshold = torch.kthvalue(scores, count, dim=1, keepdim=True).values
    return scores <= threshold


def create_mask(
    x: torch.Tensor,
    ratio: float,
    strategy: MaskStrategy | None = None,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """为一个重建目标创建 ``[B, 1, N, T]`` 布尔掩码。

    不同策略的采样单位如下：

    * ``random_time``：跨全部节点隐藏完整时间点；
    * ``random_node``：跨全部时间点隐藏完整节点；
    * ``random_point``：独立隐藏节点/时间单元；
    * ``right_half``：确定性隐藏未来一半。

    转换为整数时有意向下取整 ``dimension * ratio``。
    """

    batch_size, _, node_count, time_steps = x.shape
    selected = choose_mask_strategy() if strategy is None else strategy
    if valid_mask is not None:
        if valid_mask.shape != (batch_size, node_count) or not valid_mask.any(dim=1).all():
            raise ValueError("valid_mask must have shape [B,N] with real nodes in every sample")
        valid_mask = valid_mask.to(device=x.device, dtype=torch.bool)

    def select_real(scores, allowed):
        counts = (allowed.sum(dim=1) * ratio).long()
        ordered = scores.masked_fill(~allowed, torch.inf).sort(dim=1).values
        threshold = ordered.gather(1, (counts - 1).clamp_min(0).unsqueeze(1))
        return (scores <= threshold) & allowed & (counts > 0).unsqueeze(1)

    if selected == "random_time":
        # 每个时间点一个分数，再将选择结果扩展到所有空间节点。
        scores = torch.rand(batch_size, time_steps, device=x.device)
        mask = _lowest_score_mask(scores, int(time_steps * ratio))
        mask = mask.unsqueeze(1).expand(batch_size, node_count, time_steps)
    elif selected == "random_node":
        # 每个节点一个分数，再将选择结果扩展到完整时间窗口。
        scores = torch.rand(batch_size, node_count, device=x.device)
        mask = (
            _lowest_score_mask(scores, int(node_count * ratio))
            if valid_mask is None
            else select_real(scores, valid_mask)
        )
        mask = mask.unsqueeze(-1).expand(batch_size, node_count, time_steps)
    elif selected == "random_point":
        # 在展平的 N*T 轴上采样，然后恢复空间/时间布局。
        point_count = node_count * time_steps
        scores = torch.rand(batch_size, point_count, device=x.device)
        mask = (
            _lowest_score_mask(scores, int(point_count * ratio))
            if valid_mask is None
            else select_real(
                scores, valid_mask.unsqueeze(-1).expand(-1, -1, time_steps).reshape(batch_size, -1)
            )
        )
        mask = mask.view(batch_size, node_count, time_steps)
    elif selected == "right_half":
        # 未来半窗为重建目标，历史半窗为可见输入。
        mask = torch.zeros(
            batch_size,
            node_count,
            time_steps,
            dtype=torch.bool,
            device=x.device,
        )
        mask[..., time_steps // 2 :] = True
    else:
        raise ValueError(f"Unknown strategy: {selected}")
    mask = mask.unsqueeze(1)
    if valid_mask is not None:
        mask = mask & valid_mask[:, None, :, None]
    return mask


def apply_mask(
    x: torch.Tensor, mask: torch.Tensor, *, calendar_embedding: bool = False
) -> torch.Tensor:
    """返回掩码后的新张量，将隐藏位置填为零。"""

    if calendar_embedding:
        return torch.cat((
            x[:, :1].masked_fill(mask, 0.0), x[:, 1:3],
            x[:, 3:].masked_fill(mask, 0.0),
        ), dim=1)
    return x.masked_fill(mask.expand(-1, x.shape[1], -1, -1), 0.0)


def mask_data(
    x: torch.Tensor,
    ratio: float,
    strategy: MaskStrategy | None = None,
    valid_mask: torch.Tensor | None = None,
    *,
    calendar_embedding: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """创建掩码，并作用到已经归一化的输入批次。"""

    mask = create_mask(x, ratio, strategy, valid_mask)
    return apply_mask(x, mask, calendar_embedding=calendar_embedding), mask


def normalize_and_mask(
    x: torch.Tensor,
    ratio: float,
    strategy: MaskStrategy | None = None,
    valid_mask: torch.Tensor | None = None,
    *,
    calendar_embedding: bool = False,
    use_baseline_ratio: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """先按完整窗口归一化，再隐藏重建目标。

    该顺序与原始 UrbanFM 发布实现一致：掩码目标仍参与均值和标准差计算。
    calendar_embedding 模式仅对观测值执行此操作，日历保留原始分数编码。

    返回：
        ``(模型输入, 隐藏掩码, 流量均值, 流量标准差)``。
    """

    normalize = calendar_instance_normalize if calendar_embedding else full_window_instance_normalize
    if use_baseline_ratio:
        normalized, means, stds = baseline_ratio_instance_normalize(
            x, calendar_embedding=calendar_embedding, valid_mask=valid_mask
        )
    else:
        normalized, means, stds = normalize(x, valid_mask=valid_mask)
    model_input, mask = mask_data(
        normalized, ratio, strategy, valid_mask, calendar_embedding=calendar_embedding
    )
    return model_input, mask, means, stds


def denormalize_flow(
    prediction: torch.Tensor,
    means: torch.Tensor,
    stds: torch.Tensor,
) -> torch.Tensor:
    """把逐样本流量统计量广播到 ``[B, 1, N, T]`` 预测张量。"""

    batch_size, _, node_count, time_steps = prediction.shape
    expanded_shape = (batch_size, 1, node_count, time_steps)
    return prediction * stds.expand(expanded_shape) + means.expand(expanded_shape)
