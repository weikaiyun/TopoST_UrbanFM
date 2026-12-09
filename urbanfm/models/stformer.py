"""支持可选 FlashAttention 加速的时空 Transformer。

网络接收 ``[批次, 3, 节点, 时间]``，其中三个通道分别为流量、日内时间和
星期信息。三个输入通道首先映射为 64 维特征；随后对每个节点独立执行时间
自注意力，再对每个时刻独立执行空间自注意力；最后通过 1x1 卷积投影为单个
流量重建通道 ``[批次, 1, 节点, 时间]``。

FlashAttention 和原生 Torch 实现对外使用相同的张量布局。未安装可选扩展或
使用 CPU 时自动走原生实现，便于测试与本地开发。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


try:
    from flash_attn import flash_attn_func
except ImportError:  # CPU 或标准 PyTorch 环境使用原生注意力回退实现。
    flash_attn_func = None


def rotate_every_two(x: torch.Tensor) -> torch.Tensor:
    """执行 RoPE 使用的成对旋转 ``(-x_奇数位, x_偶数位)``。

    相邻特征坐标两两组成旋转对，因此最后一维必须是偶数；其余批次、注意力头
    和序列维度均保持不变。
    """

    first = x[..., ::2]
    second = x[..., 1::2]
    return torch.stack((-second, first), dim=-1).flatten(-2)


def apply_rotary_pos_emb(
    x: torch.Tensor,
    sin: torch.Tensor,
    cos: torch.Tensor,
) -> torch.Tensor:
    """不显式构造旋转矩阵，直接应用旋转位置编码。

    ``sin`` 和 ``cos`` 会在 ``x`` 的前导维度上广播；通过
    ``x*cos + rotate(x)*sin``，让每一对相邻特征按当前位置对应的角度旋转。
    """

    return x * cos + rotate_every_two(x) * sin


def get_sin_cos_emb(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """生成形状为 ``[1, L, Dh]``、可广播的 RoPE 正弦和余弦表。

    频率采用以 10000 为底的几何尺度。相位与三角函数先用 float32 计算，避免
    bfloat16 带来不必要的精度损失，构造完成后再转换成注意力输入的数据类型。
    每个频率连续重复两次，与 ``rotate_every_two`` 的相邻维度配对一致。
    """

    inverse_frequency = 1.0 / (
        10000
        ** (
            torch.arange(
                0,
                head_dim,
                2,
                device=device,
                dtype=torch.float,
            )
            / head_dim
        )
    )
    positions = torch.arange(
        seq_len, device=device, dtype=torch.float
    )
    sinusoid = torch.einsum("i,j->ij", positions, inverse_frequency)
    sin = torch.sin(sinusoid).repeat_interleave(2, dim=-1)
    cos = torch.cos(sinusoid).repeat_interleave(2, dim=-1)
    return sin.unsqueeze(0).to(dtype), cos.unsqueeze(0).to(dtype)


class AttentionLayerFlash(nn.Module):
    """可用时采用 FlashAttention 的多头自注意力层。

    对外输入和输出均为 ``[B, L, D]``。内部 Q/K/V 使用
    ``[B, L, H, Dh]``，可直接传给 ``flash_attn_func``；原生 Torch 回退路径
    会临时转换为常见的 ``[B, H, L, Dh]`` 布局。
    """

    def __init__(self, model_dim, num_heads=8, mask=False):
        """创建 ``num_heads`` 个注意力头共用的 QKV 联合投影和输出投影。"""

        super().__init__()
        if model_dim % num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.mask = mask
        self.head_dim = model_dim // num_heads
        self.Wqkv = nn.Linear(model_dim, 3 * model_dim)
        self.out_proj = nn.Linear(model_dim, model_dim)

    def forward(self, x, pos_emb=None):
        """投影得到 Q/K/V，可选应用 RoPE，然后计算自注意力。"""

        batch_size, sequence_length, _ = x.shape
        # 联合投影更高效，也能保持原始参数布局；随后沿最后一维等分成 Q、K、V。
        query, key, value = self.Wqkv(x).chunk(3, dim=-1)
        query = query.view(
            batch_size, sequence_length, self.num_heads, self.head_dim
        )
        key = key.view(
            batch_size, sequence_length, self.num_heads, self.head_dim
        )
        value = value.view(
            batch_size, sequence_length, self.num_heads, self.head_dim
        )

        if pos_emb is not None:
            sin, cos = pos_emb
            # 将注意力头折叠进批次维，使同一份 [1,L,Dh] RoPE 表可广播到所有
            # 样本和注意力头，无需真实复制数据。
            query_rope = query.transpose(1, 2).reshape(
                -1, sequence_length, self.head_dim
            )
            key_rope = key.transpose(1, 2).reshape(
                -1, sequence_length, self.head_dim
            )
            query_rope = apply_rotary_pos_emb(query_rope, sin, cos)
            key_rope = apply_rotary_pos_emb(key_rope, sin, cos)
            query = query_rope.view(
                batch_size, self.num_heads, sequence_length, self.head_dim
            ).transpose(1, 2)
            key = key_rope.view(
                batch_size, self.num_heads, sequence_length, self.head_dim
            ).transpose(1, 2)

        target_dtype = value.dtype
        query = query.to(target_dtype)
        key = key.to(target_dtype)
        value = value.to(target_dtype)

        if flash_attn_func is not None and query.is_cuda:
            # FlashAttention 需要 CUDA，并直接接收 [B,L,H,Dh]。
            output = flash_attn_func(
                query,
                key,
                value,
                causal=self.mask,
                softmax_scale=None,
            )
        else:
            # CPU 或未安装 flash-attn 时，使用下方等价的原生 Torch 计算。
            output = self._pytorch_attention(query, key, value)

        output = output.reshape(batch_size, sequence_length, self.model_dim)
        return self.out_proj(output)

    def _pytorch_attention(self, query, key, value):
        """使用原生 Torch 运算实现缩放点积注意力。"""

        # 将注意力头放到序列维之前，便于通过矩阵乘法计算每个头的注意力。
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        attention_score = torch.matmul(query, key.transpose(-2, -1))
        # 除以 sqrt(Dh)，避免单头维度增大时注意力分数方差过大。
        attention_score = attention_score / math.sqrt(self.head_dim)
        if self.mask:
            sequence_length = query.shape[-2]
            causal_mask = torch.ones(
                sequence_length,
                sequence_length,
                dtype=torch.bool,
                device=query.device,
            ).tril()
            # 因果掩码使每个查询只能关注自身及更早的位置。
            attention_score.masked_fill_(~causal_mask, -torch.inf)
        attention_score = torch.softmax(attention_score, dim=-1)
        return torch.matmul(attention_score, value).transpose(1, 2).contiguous()


class SelfAttentionLayerFlash(nn.Module):
    """沿指定张量轴执行的 Post-Norm Transformer 块。

    输入应为 ``[B, T, N, D]``。``dim=1`` 表示对每个节点分别沿时间轴做注意力；
    ``dim=2`` 表示对每个时刻分别沿节点轴做注意力。未参与注意力的轴会折叠进
    批次维，从而复用同一套注意力参数并提高计算效率。
    """

    def __init__(
        self,
        model_dim,
        feed_forward_dim=2048,
        num_heads=8,
        dropout=0.1,
        mask=False,
    ):
        """构造注意力、逐位置前馈网络、归一化层和 Dropout。"""

        super().__init__()
        self.attn = AttentionLayerFlash(model_dim, num_heads, mask)
        self.feed_forward = nn.Sequential(
            nn.Linear(model_dim, feed_forward_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feed_forward_dim, model_dim),
        )
        self.ln1 = nn.LayerNorm(model_dim)
        self.ln2 = nn.LayerNorm(model_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, dim=-2):
        """沿 ``dim`` 执行注意力，并在结束后恢复原始轴顺序。"""

        # 将待建模的轴移动到特征轴之前：[B, 其他轴, 序列, D]。
        x = x.transpose(dim, -2)
        residual = x
        batch_size, other_dim, seq_len, model_dim = x.shape
        # 将其他轴上的每个位置视为一条独立序列。
        flattened = x.reshape(batch_size * other_dim, seq_len, model_dim)
        position_embedding = get_sin_cos_emb(
            seq_len,
            self.attn.head_dim,
            x.device,
            x.dtype,
        )
        output = self.attn(flattened, pos_emb=position_embedding)
        output = output.view(batch_size, other_dim, seq_len, model_dim)
        # Post-Norm 结构：残差相加后执行 Dropout 与 LayerNorm。
        output = self.dropout1(output)
        output = self.ln1(residual + output)
        residual = output
        output = self.feed_forward(output)
        output = self.dropout2(output)
        output = self.ln2(residual + output)
        return output.transpose(dim, -2)


class STFormer(nn.Module):
    """先建模时间、再建模空间的 ``[B, C, N, T]`` Transformer。

    隐藏维度固定为 64，以保持已发布检查点的参数形状。
    ``d_model_temporal`` 和 ``d_model_spatial`` 与对应注意力头数相乘后决定
    前馈网络宽度；注意力头数同时负责切分 64 维注意力表示。
    """

    def __init__(
        self,
        d_model_spatial=64,
        n_heads_spatial=4,
        num_layers_spatial=2,
        d_model_temporal=64,
        n_heads_temporal=4,
        num_layers_temporal=2,
        dropout=0.1,
        calendar_embedding=False,
    ):
        """构造输入/输出投影以及时间、空间两组注意力堆栈。"""

        super().__init__()
        # forward 会先把通道移到最后一维，Linear 因而沿三个输入特征做投影。
        if calendar_embedding:
            from urbanfm.models.calendar import CalendarInputEmbedding

            self.input_proj = CalendarInputEmbedding(64)
        else:
            self.input_proj = nn.Linear(3, 64)
        self.attn_layers_t = nn.ModuleList(
            [
                SelfAttentionLayerFlash(
                    64,
                    d_model_temporal * n_heads_temporal,
                    n_heads_temporal,
                    dropout,
                )
                for _ in range(num_layers_temporal)
            ]
        )
        self.attn_layers_s = nn.ModuleList(
            [
                SelfAttentionLayerFlash(
                    64,
                    d_model_spatial * n_heads_spatial,
                    n_heads_spatial,
                    dropout,
                )
                for _ in range(num_layers_spatial)
            ]
        )
        self.output_proj = nn.Conv2d(
            in_channels=64, out_channels=1, kernel_size=1
        )

    def forward(self, x):
        """重建流量并返回 ``[B, 1, N, T]``。

        形状变化：
            ``[B,3,N,T] -> [B,T,N,64] -> [B,T,N,64] -> [B,1,N,T]``.
        """

        # 将三个输入通道移到最后一维，以便使用共享线性层投影。
        x = self.input_proj(x.permute(0, 3, 2, 1))
        # 时间注意力：每个节点都是一条相互独立、长度为 T 的序列。
        for attention in self.attn_layers_t:
            x = attention(x, dim=1)
        # 空间注意力：每个时刻都是一条相互独立、长度为 N 的节点序列。
        for attention in self.attn_layers_s:
            x = attention(x, dim=2)
        # Conv2d 需要 [B, 隐藏通道, 节点, 时间] 布局。
        return self.output_proj(x.transpose(1, 3))


__all__ = [
    "AttentionLayerFlash",
    "STFormer",
    "SelfAttentionLayerFlash",
    "apply_rotary_pos_emb",
    "get_sin_cos_emb",
    "rotate_every_two",
]
