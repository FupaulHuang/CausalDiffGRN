"""
graph_transformer.py

Standalone Graph Transformer layer combining GATv2 message passing
with Transformer self-attention.

This module can be used independently or as a component inside GCTEncoder.
It supports optional edge features, which can encode ChIP-seq binding
strength or co-expression correlation directly on the edges.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv


class GraphTransformerLayer(nn.Module):
    """
    A single layer of the Graph Convolution Transformer (GCT).

    Performs:
      1. GATv2 message passing (local neighborhood aggregation)
      2. Transformer self-attention (global gene–gene attention)
      3. FFN with residual connections and pre-norm

    Args:
        in_dim:             Input node feature dimension.
        out_dim:            Output node feature dimension (= hidden_dim).
        gat_heads:          Number of attention heads in GATv2.
        transformer_nhead:  Number of attention heads in Transformer.
        ffn_dim:            Hidden dimension of the Transformer FFN.
        edge_dim:           Optional edge feature dimension for GATv2.
        dropout:            Dropout probability.
        use_transformer:    Whether to apply Transformer after GAT.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        gat_heads: int = 4,
        transformer_nhead: int = 8,
        ffn_dim: int = 512,
        edge_dim: int | None = None,
        dropout: float = 0.1,
        use_transformer: bool = True,
    ):
        super().__init__()
        assert out_dim % gat_heads == 0, \
            f"out_dim ({out_dim}) must be divisible by gat_heads ({gat_heads})"

        head_dim = out_dim // gat_heads

        self.gat = GATv2Conv(
            in_channels=in_dim,
            out_channels=head_dim,
            heads=gat_heads,
            edge_dim=edge_dim,
            dropout=dropout,
            concat=True,         # concatenate multi-head outputs → out_dim
        )

        self.gat_norm = nn.LayerNorm(out_dim)
        self.gat_dropout = nn.Dropout(dropout)

        self.use_transformer = use_transformer
        if use_transformer:
            assert out_dim % transformer_nhead == 0, \
                f"out_dim ({out_dim}) must be divisible by transformer_nhead ({transformer_nhead})"

            self.transformer = nn.TransformerEncoderLayer(
                d_model=out_dim,
                nhead=transformer_nhead,
                dim_feedforward=ffn_dim,
                dropout=dropout,
                batch_first=True,
                norm_first=True,     # pre-norm for stability
                activation="gelu",
            )

        # Input projection if in_dim ≠ out_dim (for residual connection)
        if in_dim != out_dim:
            self.residual_proj: nn.Module = nn.Linear(in_dim, out_dim, bias=False)
        else:
            self.residual_proj = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,             # (N, in_dim)
        edge_index: torch.Tensor,    # (2, E)
        edge_attr: torch.Tensor | None = None,  # (E, edge_dim) optional
    ) -> torch.Tensor:
        """
        Forward pass through GATv2 + optional Transformer.

        Returns:
            Updated node features (N, out_dim).
        """
        residual = self.residual_proj(x)

        # ── GATv2 (local) ─────────────────────────────────────────────────
        if edge_attr is not None:
            h = self.gat(x, edge_index, edge_attr=edge_attr)
        else:
            h = self.gat(x, edge_index)

        h = self.gat_norm(h + residual)
        h = self.gat_dropout(h)

        # ── Transformer (global) ──────────────────────────────────────────
        if self.use_transformer:
            h_seq = h.unsqueeze(0)             # (1, N, out_dim) — batch_first
            h_seq = self.transformer(h_seq)
            h = h_seq.squeeze(0)               # (N, out_dim)

        return h


class MultiScaleGCTBlock(nn.Module):
    """
    Multi-scale GCT block that applies Graph Transformer layers at
    multiple neighborhood scales and fuses the representations.

    This is an experimental extension to capture both short-range
    (1-hop) and medium-range (2-hop) regulatory signals in a single block.

    Args:
        in_dim:    Input feature dimension.
        out_dim:   Output feature dimension.
        scales:    Tuple of hop counts to use (default: 1- and 2-hop).
        **kwargs:  Forwarded to GraphTransformerLayer.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        scales: tuple[int, ...] = (1, 2),
        **kwargs,
    ):
        super().__init__()
        self.scales = scales
        per_scale_dim = out_dim // len(scales)

        self.layers = nn.ModuleList([
            GraphTransformerLayer(in_dim, per_scale_dim, **kwargs)
            for _ in scales
        ])

        self.fusion = nn.Sequential(
            nn.Linear(per_scale_dim * len(scales), out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Apply each scale layer and fuse outputs.

        For multi-hop, we compute power graph edge_index iteratively.
        (Simple implementation: apply same layer repeatedly for k-hop effect.)
        """
        outputs = []
        h = x
        for i, layer in enumerate(self.layers):
            h_scale = layer(h if i == 0 else outputs[-1], edge_index, edge_attr)
            outputs.append(h_scale)

        return self.fusion(torch.cat(outputs, dim=-1))
