"""
gcn_layer.py

Custom GCN layers used as components in ablation studies.

Includes:
  - NormalizedGCNLayer — classic GCN with degree normalization (Kipf & Welling 2017)
  - SAGELayer         — GraphSAGE-style mean aggregation
  - ResGCNLayer       — GCN with residual connection

These are used in ablation configs (e.g., configs/ablation/no_transformer.yaml)
to replace GATv2 layers with simpler isotropic convolutions.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv, SAGEConv


class NormalizedGCNLayer(nn.Module):
    """
    Kipf & Welling GCN with optional batch normalization.

    H^{(l+1)} = σ( D̃^{-1/2} Ã D̃^{-1/2} H^{(l)} W^{(l)} )
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float = 0.1,
        use_batchnorm: bool = False,
        activation: str = "relu",
    ):
        super().__init__()
        self.conv = GCNConv(in_dim, out_dim, normalize=True, add_self_loops=True)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.BatchNorm1d(out_dim) if use_batchnorm else nn.LayerNorm(out_dim)

        if activation == "relu":
            self.act: nn.Module = nn.ReLU()
        elif activation == "gelu":
            self.act = nn.GELU()
        elif activation == "silu":
            self.act = nn.SiLU()
        else:
            raise ValueError(f"Unknown activation: {activation}")

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.conv(x, edge_index)
        h = self.norm(h)
        h = self.act(h)
        h = self.dropout(h)
        return h


class SAGELayer(nn.Module):
    """
    GraphSAGE mean aggregation layer.

    Concatenates self-embedding with mean-pooled neighbor embedding.
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.conv = SAGEConv(in_dim, out_dim, aggr="mean")
        self.norm = nn.LayerNorm(out_dim)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.conv(x, edge_index)
        h = self.norm(h)
        h = self.act(h)
        return self.dropout(h)


class ResGCNLayer(nn.Module):
    """
    GCN layer with residual connection.

    If in_dim == out_dim, uses identity skip.
    Otherwise projects the skip connection.
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.gcn = NormalizedGCNLayer(in_dim, out_dim, dropout=dropout)

        if in_dim != out_dim:
            self.skip: nn.Module = nn.Linear(in_dim, out_dim, bias=False)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.gcn(x, edge_index) + self.skip(x)
