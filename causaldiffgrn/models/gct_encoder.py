"""
gct_encoder.py

Graph Convolution Transformer (GCT) encoder.

Alternates between GATv2 graph attention layers (local neighborhood
aggregation) and Transformer encoder layers (global gene–gene attention),
producing a latent representation H ∈ R^{N × d} for each gene.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv


class BioPositionalEncoding(nn.Module):
    """
    Biological positional encoding for gene nodes.

    Concatenates three sources of structural and biological context:
      - Laplacian eigenvector encoding (graph-structural)
      - Pathway co-membership embedding (biological)
      - TF family embedding (regulatory role)
    """

    def __init__(
        self,
        spectral_k: int = 16,
        pathway_dim: int = 64,
        tf_family_dim: int = 16,
        num_tf_families: int = 64,
    ):
        super().__init__()
        self.spectral_k = spectral_k
        self.pathway_proj = nn.Linear(pathway_dim, pathway_dim)
        self.tf_family_emb = nn.Embedding(num_tf_families + 1, tf_family_dim, padding_idx=0)
        self.out_dim = spectral_k + pathway_dim + tf_family_dim

    def forward(
        self,
        spectral_enc: torch.Tensor,    # (N, spectral_k)
        pathway_enc: torch.Tensor,     # (N, pathway_dim)
        tf_family_ids: torch.Tensor,   # (N,) int, 0 for non-TF genes
    ) -> torch.Tensor:
        """Returns positional encoding tensor of shape (N, out_dim)."""
        spec = spectral_enc
        path = self.pathway_proj(pathway_enc)
        tf = self.tf_family_emb(tf_family_ids)
        return torch.cat([spec, path, tf], dim=-1)


class GCTLayer(nn.Module):
    """
    One GCT block: two GATv2 layers followed by a Transformer encoder layer.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        gat_heads: int = 4,
        transformer_nhead: int = 8,
        transformer_ffn_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert hidden_dim % gat_heads == 0, "hidden_dim must be divisible by gat_heads"
        head_dim = hidden_dim // gat_heads

        self.gat1 = GATv2Conv(in_dim, head_dim, heads=gat_heads, dropout=dropout, concat=True)
        self.gat2 = GATv2Conv(hidden_dim, head_dim, heads=gat_heads, dropout=dropout, concat=True)

        self.transformer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=transformer_nhead,
            dim_feedforward=transformer_ffn_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,  # pre-norm for training stability
        )

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,          # (N, in_dim)
        edge_index: torch.Tensor, # (2, E)
    ) -> torch.Tensor:
        """Returns updated node embeddings (N, hidden_dim)."""
        # Two GATv2 layers with residual connections
        h = self.gat1(x, edge_index)            # (N, hidden_dim)
        h = torch.relu(self.norm1(h))
        h = self.gat2(h, edge_index)            # (N, hidden_dim)
        h = torch.relu(self.norm2(h))

        # Transformer: treat all N genes as a sequence
        # Unsqueeze for batch dimension (batch_first=True)
        h = h.unsqueeze(0)                      # (1, N, hidden_dim)
        h = self.transformer(h)                 # (1, N, hidden_dim)
        h = h.squeeze(0)                        # (N, hidden_dim)

        return h


class GCTEncoder(nn.Module):
    """
    Full GCT Encoder: stacked GCTLayer blocks with input projection
    and final layer normalization.

    Args:
        input_dim:              Node feature dimension (default 196).
        hidden_dim:             Hidden embedding dimension.
        output_dim:             Output embedding dimension.
        num_gat_layers:         Total number of GATv2 layers (must be even).
        gat_heads:              Attention heads per GATv2 layer.
        num_transformer_layers: Number of Transformer layers inserted.
        transformer_nhead:      Attention heads per Transformer layer.
        transformer_ffn_dim:    FFN hidden dim in Transformer.
        dropout:                Dropout probability.
    """

    def __init__(
        self,
        input_dim: int = 196,
        hidden_dim: int = 256,
        output_dim: int = 256,
        num_gat_layers: int = 4,
        gat_heads: int = 4,
        num_transformer_layers: int = 2,
        transformer_nhead: int = 8,
        transformer_ffn_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        # One GCTLayer = 2 GATv2 + 1 Transformer; num_transformer_layers blocks
        self.layers = nn.ModuleList([
            GCTLayer(
                in_dim=hidden_dim,
                hidden_dim=hidden_dim,
                gat_heads=gat_heads,
                transformer_nhead=transformer_nhead,
                transformer_ffn_dim=transformer_ffn_dim,
                dropout=dropout,
            )
            for _ in range(num_transformer_layers)
        ])

        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(
        self,
        x: torch.Tensor,          # (N, input_dim) node features
        edge_index: torch.Tensor, # (2, E) prior graph edges
    ) -> torch.Tensor:
        """
        Returns gene embedding matrix H of shape (N, output_dim).
        """
        h = self.input_proj(x)

        for layer in self.layers:
            h = h + layer(h, edge_index)   # residual connection across layers

        h = self.output_proj(h)
        return h                           # (N, output_dim)
