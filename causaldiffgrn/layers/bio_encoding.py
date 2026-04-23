"""
bio_encoding.py

Biological positional encodings for gene nodes.

Three complementary encodings are concatenated before the first GCTLayer:
  1. Spectral encoding  — Laplacian eigenvectors (graph-structural context)
  2. Pathway embedding  — Reactome/MSigDB co-membership (biological context)
  3. TF family embedding — learned TF family ID embedding (regulatory role)

These replace sinusoidal positional encodings, which are not meaningful
for gene graphs (gene indices carry no positional semantics).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PathwayEmbedding(nn.Module):
    """
    Projects a pre-computed pathway co-membership embedding to a
    fixed-dimension output space via a learnable linear layer + LayerNorm.

    Input:  (N, pathway_input_dim)  — raw pathway embedding (e.g., PCA of co-membership)
    Output: (N, pathway_output_dim)
    """

    def __init__(self, input_dim: int = 64, output_dim: int = 64):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class TFFamilyEmbedding(nn.Module):
    """
    Learnable embedding for TF structural family membership.

    Non-TF genes receive the padding embedding (index 0).
    TF genes with family ID > 0 get a dedicated embedding.

    Input:  (N,) integer family IDs
    Output: (N, emb_dim)
    """

    def __init__(self, num_families: int = 64, emb_dim: int = 16):
        super().__init__()
        # padding_idx=0 → zero embedding for non-TF genes
        self.embedding = nn.Embedding(num_families + 1, emb_dim, padding_idx=0)

    def forward(self, family_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(family_ids)


class SpectralEncoder(nn.Module):
    """
    Light linear projection of pre-computed Laplacian eigenvectors.

    Input:  (N, k)        — k Laplacian eigenvectors
    Output: (N, output_dim)
    """

    def __init__(self, k: int = 16, output_dim: int = 16):
        super().__init__()
        self.proj = nn.Linear(k, output_dim)

    def forward(self, eigvecs: torch.Tensor) -> torch.Tensor:
        return self.proj(eigvecs)


class BioPositionalEncoding(nn.Module):
    """
    Full biological positional encoding module.

    Concatenates spectral, pathway, and TF-family encodings
    and optionally projects to a target dimension.

    Args:
        spectral_k:          Number of Laplacian eigenvectors.
        pathway_input_dim:   Dimension of input pathway embeddings.
        pathway_output_dim:  Projected pathway embedding dimension.
        tf_family_dim:       TF family embedding dimension.
        num_tf_families:     Number of TF family categories.
        output_dim:          If provided, add a final projection to this dim.
                             Otherwise output dim = spectral_k + pathway_output_dim + tf_family_dim.
    """

    def __init__(
        self,
        spectral_k: int = 16,
        pathway_input_dim: int = 64,
        pathway_output_dim: int = 64,
        tf_family_dim: int = 16,
        num_tf_families: int = 64,
        output_dim: int | None = None,
    ):
        super().__init__()

        self.spectral_enc = SpectralEncoder(k=spectral_k, output_dim=spectral_k)
        self.pathway_emb = PathwayEmbedding(pathway_input_dim, pathway_output_dim)
        self.tf_family_emb = TFFamilyEmbedding(num_tf_families, tf_family_dim)

        concat_dim = spectral_k + pathway_output_dim + tf_family_dim

        if output_dim is not None and output_dim != concat_dim:
            self.out_proj: nn.Module = nn.Sequential(
                nn.Linear(concat_dim, output_dim),
                nn.LayerNorm(output_dim),
            )
            self.out_dim = output_dim
        else:
            self.out_proj = nn.Identity()
            self.out_dim = concat_dim

    def forward(
        self,
        eigvecs: torch.Tensor,       # (N, spectral_k)
        pathway_embs: torch.Tensor,  # (N, pathway_input_dim)
        tf_family_ids: torch.Tensor, # (N,) int
    ) -> torch.Tensor:
        """
        Returns positional encoding tensor of shape (N, out_dim).
        """
        spec = self.spectral_enc(eigvecs)          # (N, spectral_k)
        path = self.pathway_emb(pathway_embs)      # (N, pathway_output_dim)
        tf = self.tf_family_emb(tf_family_ids)     # (N, tf_family_dim)

        enc = torch.cat([spec, path, tf], dim=-1)  # (N, concat_dim)
        return self.out_proj(enc)                  # (N, out_dim)


class NullPositionalEncoding(nn.Module):
    """
    Zero positional encoding — used when no positional features are available.
    Returns a zero tensor of shape (N, output_dim).
    """

    def __init__(self, output_dim: int = 32):
        super().__init__()
        self.out_dim = output_dim

    def forward(self, num_nodes: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(num_nodes, self.out_dim, device=device)
