"""Independent calendar embeddings for the five-minute UrbanFM data grid."""

import torch
from torch import nn


class CalendarInputEmbedding(nn.Module):
    """Embed [value, fractional day, fractional weekday, optional ratio].

    Calendar values must retain at least float32 precision; the observation and
    optional ratio enter the low-precision linear projection without scaling
    calendars. All current UrbanFM sampling intervals lie on a
    five-minute grid (288 slots/day).
    """

    def __init__(self, hidden_dim: int = 64, use_baseline_ratio: bool = False):
        super().__init__()
        self.use_baseline_ratio = use_baseline_ratio
        self.value_projection = nn.Linear(1 + int(use_baseline_ratio), hidden_dim)
        self.tod_embedding = nn.Embedding(288, hidden_dim)
        self.dow_embedding = nn.Embedding(7, hidden_dim)
        nn.init.normal_(self.tod_embedding.weight, std=0.02)
        nn.init.normal_(self.dow_embedding.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != 3 + int(self.use_baseline_ratio) or x.dtype not in (torch.float32, torch.float64):
            raise ValueError("calendar inputs require matching channels in float32 or float64")
        calendar = x[..., 1:3]
        if not torch.isfinite(calendar).all() or (calendar < 0).any() or (calendar >= 1).any():
            raise ValueError("calendar fractions must be finite and in [0, 1)")
        tod = (calendar[..., 0] * 288).round().long().clamp(max=287)
        dow = (calendar[..., 1] * 7).round().long()
        if (dow > 6).any():
            raise ValueError("weekday must encode Monday=0 through Sunday=6, divided by 7")
        value = x[..., :1].to(self.value_projection.weight.dtype)
        if self.use_baseline_ratio:
            value = torch.cat((value, x[..., 3:4].to(value.dtype)), dim=-1)
        return self.value_projection(value) + self.tod_embedding(tod) + self.dow_embedding(dow)
