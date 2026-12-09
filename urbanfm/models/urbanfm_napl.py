"""Topology-conditioned NAPL variant of the UrbanFM STFormer backbone.

This model preserves UrbanFM's ``[B, 3, N, T] -> [B, 1, N, T]`` contract.
Topology-derived node codes generate a separate temporal Q and K projection
for every node (NAPL), while V and the output projection remain shared. Spatial
attention additionally receives the normalized adjacency as a learnable
per-head score bias. With ``spatial_napl=True``, the same node codes also
generate spatial Q/K using independent parameter pools; spatial V and the
output projection stay shared across nodes.
Set ``spatial_bias=False`` to omit the adjacency score bias while retaining
topology conditioning and padding masks.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .stformer import (
    AttentionLayerFlash,
    apply_rotary_pos_emb,
    flash_attn_func,
    get_sin_cos_emb,
)


class NAPLLinear(nn.Module):
    """Generate per-sample, per-node linear weights from compact node codes."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        node_dim: int,
        bias: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.node_dim = node_dim
        self.weights_pool = nn.Parameter(
            torch.empty(node_dim, in_features, out_features)
        )
        if bias:
            self.bias_pool = nn.Parameter(torch.empty(node_dim, out_features))
        else:
            self.register_parameter("bias_pool", None)
        self.reset_parameters()

    def reset_parameters(self):
        """Use the same pool initialization as the OpenCity NAPL layer."""

        nn.init.xavier_uniform_(self.weights_pool)
        if self.bias_pool is not None:
            nn.init.xavier_uniform_(self.bias_pool)

    def forward(
        self, x: torch.Tensor, node_embeddings: torch.Tensor
    ) -> torch.Tensor:
        """Project ``x[B,T,N,I]`` with codes ``E[B,N,K]``."""

        if x.ndim != 4:
            raise ValueError(f"x must have shape [B,T,N,D], got {tuple(x.shape)}")
        if node_embeddings.ndim == 2:
            node_embeddings = node_embeddings.unsqueeze(0).expand(
                x.shape[0], -1, -1
            )
        expected = (x.shape[0], x.shape[2], self.node_dim)
        if tuple(node_embeddings.shape) != expected:
            raise ValueError(
                f"node embeddings must have shape {expected}, got "
                f"{tuple(node_embeddings.shape)}"
            )
        weights = torch.einsum(
            "bnk,kio->bnio", node_embeddings, self.weights_pool
        )
        output = torch.einsum("btni,bnio->btno", x, weights)
        if self.bias_pool is not None:
            bias = torch.einsum(
                "bnk,ko->bno", node_embeddings, self.bias_pool
            )
            output = output + bias.unsqueeze(1)
        return output


class DenseGINLayer(nn.Module):
    """Weighted dense GIN layer for small, batched spatial patch graphs."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, adjacency: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Aggregate with the normalized adjacency before applying the MLP."""

        return self.mlp(torch.matmul(adjacency, x))


class TopologyEncoder(nn.Module):
    """Encode identity-free SAT descriptors with a shared graph network."""

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int,
        output_dim: int,
        napl_dim: int,
        dropout: float,
        num_layers: int = 3,
    ):
        super().__init__()
        if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers < 1:
            raise ValueError("topology_num_layers must be a positive integer")
        self.feature_dim = feature_dim
        self.layers = nn.ModuleList(
            [
                DenseGINLayer(
                    feature_dim if index == 0 else hidden_dim,
                    hidden_dim,
                    output_dim if index == num_layers - 1 else hidden_dim,
                )
                for index in range(num_layers)
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()
        self.napl_projection = nn.Linear(output_dim, napl_dim)
        self.node_embedding_norm = nn.LayerNorm(napl_dim)

    def forward(
        self,
        adjacency: torch.Tensor,
        structural_features: torch.Tensor,
    ) -> torch.Tensor:
        """Return compact topology codes ``[B,N,napl_dim]``."""

        if adjacency.ndim != 3 or adjacency.shape[-1] != adjacency.shape[-2]:
            raise ValueError(
                "adjacency must have shape [B,N,N], got "
                f"{tuple(adjacency.shape)}"
            )
        if structural_features.ndim != 3:
            raise ValueError(
                "structural_features must have shape [B,N,F], got "
                f"{tuple(structural_features.shape)}"
            )
        if structural_features.shape[-1] != self.feature_dim:
            raise ValueError(
                f"expected {self.feature_dim} structural features, got "
                f"{structural_features.shape[-1]}"
            )
        if adjacency.shape[:2] != structural_features.shape[:2]:
            raise ValueError(
                "adjacency and structural_features batch/node dimensions differ: "
                f"{tuple(adjacency.shape)} versus {tuple(structural_features.shape)}"
            )

        x = structural_features
        for index, layer in enumerate(self.layers):
            x = layer(adjacency, x)
            if index + 1 < len(self.layers):
                x = self.dropout(self.activation(x))
        return self.node_embedding_norm(self.napl_projection(x))


class NodeAdaptiveTemporalAttention(nn.Module):
    """Temporal attention with NAPL Q/K and shared V/output projections."""

    def __init__(self, model_dim: int, num_heads: int, napl_dim: int):
        super().__init__()
        if model_dim % num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.head_dim = model_dim // num_heads
        self.query_projection = NAPLLinear(model_dim, model_dim, napl_dim)
        self.key_projection = NAPLLinear(model_dim, model_dim, napl_dim)
        self.value_projection = nn.Linear(model_dim, model_dim)
        self.output_projection = nn.Linear(model_dim, model_dim)

    def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        """Apply RoPE to ``[B*N,T,H,Dh]`` without copying the position table."""

        batch_nodes, time_steps, num_heads, head_dim = x.shape
        sin, cos = get_sin_cos_emb(time_steps, head_dim, x.device, x.dtype)
        flattened = x.permute(0, 2, 1, 3).reshape(
            batch_nodes * num_heads, time_steps, head_dim
        )
        flattened = apply_rotary_pos_emb(flattened, sin, cos)
        return flattened.view(
            batch_nodes, num_heads, time_steps, head_dim
        ).permute(0, 2, 1, 3).contiguous()

    def _native_attention(self, query, key, value):
        """Scaled dot-product attention for CPU or installations without FlashAttention."""

        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        scores = torch.matmul(query, key.transpose(-2, -1))
        scores = scores / math.sqrt(self.head_dim)
        weights = torch.softmax(scores, dim=-1)
        return torch.matmul(weights, value).transpose(1, 2).contiguous()

    def forward(
        self, x: torch.Tensor, node_embeddings: torch.Tensor
    ) -> torch.Tensor:
        """Attend over time independently for every topology-conditioned node."""

        batch_size, time_steps, node_count, _ = x.shape
        query = self.query_projection(x, node_embeddings)
        key = self.key_projection(x, node_embeddings)
        value = self.value_projection(x)

        def split_heads(tensor):
            return tensor.view(
                batch_size, time_steps, node_count, self.num_heads, self.head_dim
            ).permute(0, 2, 1, 3, 4).reshape(
                batch_size * node_count,
                time_steps,
                self.num_heads,
                self.head_dim,
            )

        query = self._apply_rope(split_heads(query))
        key = self._apply_rope(split_heads(key))
        value = split_heads(value)
        if flash_attn_func is not None and query.is_cuda:
            output = flash_attn_func(
                query,
                key,
                value,
                causal=False,
                softmax_scale=None,
            )
        else:
            output = self._native_attention(query, key, value)
        output = output.reshape(
            batch_size, node_count, time_steps, self.model_dim
        ).permute(0, 2, 1, 3)
        return self.output_projection(output)


class NodeAdaptiveTemporalLayer(nn.Module):
    """UrbanFM's post-norm temporal Transformer block with NAPL attention."""

    def __init__(
        self,
        model_dim: int,
        feed_forward_dim: int,
        num_heads: int,
        napl_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.attention = NodeAdaptiveTemporalAttention(
            model_dim, num_heads, napl_dim
        )
        self.feed_forward = nn.Sequential(
            nn.Linear(model_dim, feed_forward_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feed_forward_dim, model_dim),
        )
        self.norm1 = nn.LayerNorm(model_dim)
        self.norm2 = nn.LayerNorm(model_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, node_embeddings: torch.Tensor
    ) -> torch.Tensor:
        residual = x
        x = self.dropout1(self.attention(x, node_embeddings))
        x = self.norm1(residual + x)
        residual = x
        x = self.dropout2(self.feed_forward(x))
        return self.norm2(residual + x)


class TopologyBiasedSpatialLayer(nn.Module):
    """Spatial attention with optional adjacency bias and node-adaptive Q/K."""

    def __init__(
        self,
        model_dim: int,
        feed_forward_dim: int,
        num_heads: int,
        dropout: float,
        spatial_rope_type: str = "index",
        wire_dim: int = 8,
        spatial_napl: bool = False,
        napl_dim: int = 8,
        spatial_bias: bool = True,
    ):
        super().__init__()
        if not isinstance(spatial_napl, bool):
            raise ValueError("spatial_napl must be a boolean")
        if not isinstance(spatial_bias, bool):
            raise ValueError("spatial_bias must be a boolean")
        if model_dim % num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")
        if spatial_rope_type not in {"index", "wire", "none"}:
            raise ValueError("spatial_rope_type must be index, wire, or none")
        if wire_dim <= 0:
            raise ValueError("wire_dim must be positive")
        if spatial_rope_type == "wire" and (model_dim // num_heads) % 2:
            raise ValueError("WIRE requires an even attention head dimension")
        self.spatial_rope_type = spatial_rope_type
        self.wire_dim = wire_dim
        self.spatial_napl = spatial_napl
        self.spatial_bias = spatial_bias
        if spatial_napl:
            self.query_projection = NAPLLinear(model_dim, model_dim, napl_dim)
            self.key_projection = NAPLLinear(model_dim, model_dim, napl_dim)
            self.value_projection = nn.Linear(model_dim, model_dim)
            self.output_projection = nn.Linear(model_dim, model_dim)
        else:
            # Preserve the legacy parameter names and initialization order.
            self.attn = AttentionLayerFlash(model_dim, num_heads)
        self.num_heads = num_heads
        self.head_dim = model_dim // num_heads
        if spatial_bias:
            self.adjacency_bias_scale = nn.Parameter(torch.zeros(num_heads))
        else:
            self.register_parameter("adjacency_bias_scale", None)
        self.feed_forward = nn.Sequential(
            nn.Linear(model_dim, feed_forward_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feed_forward_dim, model_dim),
        )
        self.ln1 = nn.LayerNorm(model_dim)
        self.ln2 = nn.LayerNorm(model_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        # One learned spectral-to-angle map per layer, shared by Q and K.
        # RoPE adds no parameters or random draws in index/none modes.
        if spatial_rope_type == "wire":
            self.wire_omega = nn.Linear(wire_dim, model_dim // 2, bias=False)

    def _apply_rope(
        self, tensor: torch.Tensor, spectral_positions: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.spatial_rope_type == "none":
            return tensor
        batch_size, time_steps, num_heads, node_count, head_dim = tensor.shape
        if self.spatial_rope_type == "wire":
            if spectral_positions is None:
                raise ValueError("WIRE requires spectral_positions from a METIS batch")
            expected = (batch_size, node_count, self.wire_dim)
            if tuple(spectral_positions.shape) != expected:
                raise ValueError(f"spectral_positions must have shape {expected}")
            # Compute angles in float32 even when model weights use bfloat16.
            with torch.autocast(device_type=tensor.device.type, enabled=False):
                angles = F.linear(
                    spectral_positions.to(device=tensor.device, dtype=torch.float32),
                    self.wire_omega.weight.float(),
                )
                angles = angles.view(batch_size, node_count, num_heads, head_dim // 2)
                angles = angles.permute(0, 2, 1, 3).unsqueeze(1)
                sin = angles.sin().repeat_interleave(2, dim=-1)
                cos = angles.cos().repeat_interleave(2, dim=-1)
                rotated = apply_rotary_pos_emb(tensor.float(), sin, cos)
            return rotated.to(tensor.dtype)
        sin, cos = get_sin_cos_emb(node_count, head_dim, tensor.device, tensor.dtype)
        flattened = tensor.reshape(batch_size * time_steps * num_heads, node_count, head_dim)
        return apply_rotary_pos_emb(flattened, sin, cos).view_as(tensor)

    def forward(
        self,
        x: torch.Tensor,
        adjacency: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        spectral_positions: torch.Tensor | None = None,
        node_embeddings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"x must have shape [B,T,N,D], got {tuple(x.shape)}")
        expected_adjacency = (x.shape[0], x.shape[2], x.shape[2])
        if tuple(adjacency.shape) != expected_adjacency:
            raise ValueError(
                f"adjacency must have shape {expected_adjacency}, got {tuple(adjacency.shape)}"
            )

        batch_size, time_steps, node_count, model_dim = x.shape
        if self.spatial_napl:
            if node_embeddings is None:
                raise ValueError("spatial_napl requires node_embeddings from the topology encoder")
            query = self.query_projection(x, node_embeddings)
            key = self.key_projection(x, node_embeddings)
            value = self.value_projection(x)
        else:
            query, key, value = self.attn.Wqkv(x).chunk(3, dim=-1)

        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.view(
                batch_size,
                time_steps,
                node_count,
                self.num_heads,
                self.head_dim,
            ).permute(0, 1, 3, 2, 4)

        query = self._apply_rope(split_heads(query), spectral_positions)
        key = self._apply_rope(split_heads(key), spectral_positions)
        value = split_heads(value)
        attention_bias = None
        if self.spatial_bias:
            adjacency = adjacency.to(device=query.device, dtype=query.dtype)
            scale = self.adjacency_bias_scale.to(dtype=query.dtype)
            attention_bias = adjacency[:, None, None, :, :] * scale[None, None, :, None, None]
        if valid_mask is not None:
            key_mask = valid_mask[:, None, None, None, :]
            if attention_bias is None:
                # SDPA boolean masks use True for keys that may be attended to.
                attention_bias = key_mask
            else:
                attention_bias = attention_bias.masked_fill(~key_mask, -torch.inf)
        output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_bias,
            dropout_p=0.0,
            is_causal=False,
        )
        output = (
            output.permute(0, 1, 3, 2, 4)
            .contiguous()
            .view(batch_size, time_steps, node_count, model_dim)
        )
        if self.spatial_napl:
            output = self.output_projection(output)
        else:
            output = self.attn.out_proj(output)

        residual = x
        output = self.dropout1(output)
        output = self.ln1(residual + output)
        residual = output
        output = self.dropout2(self.feed_forward(output))
        output = self.ln2(residual + output)
        if valid_mask is not None:
            output = output.masked_fill(~valid_mask[:, None, :, None], 0)
        return output


class UrbanFMNAPL(nn.Module):
    """STFormer with topology-conditioned temporal and spatial attention."""

    def __init__(
        self,
        d_model_spatial: int = 64,
        n_heads_spatial: int = 4,
        num_layers_spatial: int = 2,
        d_model_temporal: int = 64,
        n_heads_temporal: int = 4,
        num_layers_temporal: int = 2,
        dropout: float = 0.1,
        topology_feature_dim: int = 10,
        topology_hidden_dim: int = 64,
        topology_out_dim: int = 64,
        topology_dropout: float = 0.1,
        napl_dim: int = 8,
        spatial_rope_type: str = "index",
        wire_dim: int = 8,
        topology_num_layers: int = 3,
        spatial_napl: bool = False,
        spatial_bias: bool = True,
        calendar_embedding: bool = False,
        use_baseline_ratio: bool = False,
    ):
        super().__init__()
        if not isinstance(spatial_napl, bool):
            raise ValueError("spatial_napl must be a boolean")
        if not isinstance(spatial_bias, bool):
            raise ValueError("spatial_bias must be a boolean")
        self.calendar_embedding = calendar_embedding
        if not isinstance(use_baseline_ratio, bool):
            raise ValueError("use_baseline_ratio must be a boolean")
        self.use_baseline_ratio = use_baseline_ratio
        if calendar_embedding:
            from urbanfm.models.calendar import CalendarInputEmbedding

            self.input_projection = CalendarInputEmbedding(64, use_baseline_ratio=use_baseline_ratio)
        else:
            self.input_projection = nn.Linear(3 + int(use_baseline_ratio), 64)
        self.topology_encoder = TopologyEncoder(
            topology_feature_dim,
            topology_hidden_dim,
            topology_out_dim,
            napl_dim,
            topology_dropout,
            num_layers=topology_num_layers,
        )
        self.temporal_layers = nn.ModuleList(
            [
                NodeAdaptiveTemporalLayer(
                    64,
                    d_model_temporal * n_heads_temporal,
                    n_heads_temporal,
                    napl_dim,
                    dropout,
                )
                for _ in range(num_layers_temporal)
            ]
        )
        self.spatial_layers = nn.ModuleList(
            [
                TopologyBiasedSpatialLayer(
                    64,
                    d_model_spatial * n_heads_spatial,
                    n_heads_spatial,
                    dropout,
                    spatial_rope_type,
                    wire_dim,
                    spatial_napl=spatial_napl,
                    napl_dim=napl_dim,
                    spatial_bias=spatial_bias,
                )
                for _ in range(num_layers_spatial)
            ]
        )
        self.output_projection = nn.Conv2d(64, 1, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        adjacency: torch.Tensor,
        structural_features: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        spectral_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reconstruct flow while conditioning NAPL weights on patch topology."""

        channels = 3 + int(self.use_baseline_ratio)
        if x.ndim != 4 or x.shape[1] != channels:
            raise ValueError(f"x must have shape [B,{channels},N,T], got {tuple(x.shape)}")
        if adjacency.shape[0] != x.shape[0] or adjacency.shape[1] != x.shape[2]:
            raise ValueError(
                "topology does not match x batch/node dimensions: "
                f"x={tuple(x.shape)}, adjacency={tuple(adjacency.shape)}"
            )
        if valid_mask is not None:
            if valid_mask.shape != (x.shape[0], x.shape[2]):
                raise ValueError("valid_mask must have shape [B,N]")
            valid_mask = valid_mask.to(device=x.device, dtype=torch.bool)
            if not valid_mask.any(dim=1).all():
                raise ValueError("each sample must contain at least one real node")
            x = x.masked_fill(~valid_mask[:, None, :, None], 0)
            adjacency = adjacency.masked_fill(~(valid_mask[:, :, None] & valid_mask[:, None, :]), 0)
            structural_features = structural_features.masked_fill(~valid_mask[:, :, None], 0)
            if spectral_positions is not None:
                spectral_positions = spectral_positions.masked_fill(~valid_mask[:, :, None], 0)
        node_embeddings = self.topology_encoder(adjacency, structural_features)
        hidden = self.input_projection(x.permute(0, 3, 2, 1))
        if self.calendar_embedding and valid_mask is not None:
            hidden = hidden.masked_fill(~valid_mask[:, None, :, None], 0)
        for layer in self.temporal_layers:
            hidden = layer(hidden, node_embeddings)
            if valid_mask is not None:
                hidden = hidden.masked_fill(~valid_mask[:, None, :, None], 0)
        for layer in self.spatial_layers:
            hidden = layer(
                hidden, adjacency, valid_mask, spectral_positions,
                node_embeddings=node_embeddings,
            )
        output = self.output_projection(hidden.transpose(1, 3))
        if valid_mask is not None:
            output = output.masked_fill(~valid_mask[:, None, :, None], 0)
        return output


__all__ = [
    "NAPLLinear",
    "NodeAdaptiveTemporalAttention",
    "TopologyBiasedSpatialLayer",
    "TopologyEncoder",
    "UrbanFMNAPL",
]
