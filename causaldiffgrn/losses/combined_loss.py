"""
combined_loss.py

Unified loss orchestrator for CausalDiffGRN.

Manages curriculum-aware weighting of:
  - Diffusion ELBO (L_diffusion)
  - Causal acyclicity loss (L_causal)
  - Supervised TF–target BCE (L_supervised)

Also logs a breakdown dict for Lightning logger compatibility.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class LossBreakdown:
    total: torch.Tensor
    supervised: torch.Tensor | None = None
    diffusion: torch.Tensor | None = None
    causal: torch.Tensor | None = None
    h_val: float = 0.0

    def to_log_dict(self, prefix: str = "") -> dict[str, torch.Tensor | float]:
        d: dict[str, torch.Tensor | float] = {"total_loss": self.total}
        if self.supervised is not None:
            d[f"{prefix}loss_supervised"] = self.supervised
        if self.diffusion is not None:
            d[f"{prefix}loss_diffusion"] = self.diffusion
        if self.causal is not None:
            d[f"{prefix}loss_causal"] = self.causal
        d[f"{prefix}h_val"] = self.h_val
        return d


class SupervisedEdgeLoss(nn.Module):
    """
    Binary cross-entropy loss over known TF–target edges.

    Handles class imbalance via pos_weight proportional to the
    negative-to-positive ratio.
    """

    def __init__(self, neg_pos_ratio: float = 5.0):
        super().__init__()
        self.neg_pos_ratio = neg_pos_ratio

    def forward(
        self,
        H: torch.Tensor,          # (N, emb_dim) gene embeddings
        edge_head: nn.Module,      # EdgeClassifierHead
        pos_edge_index: torch.Tensor,  # (2, P)
        neg_edge_index: torch.Tensor,  # (2, Q)
    ) -> torch.Tensor:
        pos_logits = edge_head(H, pos_edge_index)
        neg_logits = edge_head(H, neg_edge_index)

        logits = torch.cat([pos_logits, neg_logits])
        labels = torch.cat([
            torch.ones_like(pos_logits),
            torch.zeros_like(neg_logits),
        ])

        # Up-weight positive class inversely to its frequency
        pos_weight = torch.tensor(self.neg_pos_ratio, device=logits.device)
        return F.binary_cross_entropy_with_logits(
            logits, labels, pos_weight=pos_weight
        )
