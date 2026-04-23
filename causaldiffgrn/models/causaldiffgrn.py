"""
causaldiffgrn.py

Full CausalDiffGRN model assembly.

Combines:
  - GCTEncoder: graph convolution transformer for gene embeddings
  - GRNDiffusion: score-based diffusion for adjacency matrix generation
  - CausalLoss: NOTEARS DAG acyclicity constraint
  - Edge classifier head: discriminative MLP for direct edge scoring

Used in both training (via Trainer) and inference (via scripts/infer.py).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data

from causaldiffgrn.models.gct_encoder import GCTEncoder
from causaldiffgrn.models.diffusion import GRNDiffusion
from causaldiffgrn.models.causal_module import CausalLoss, notears_h


class EdgeClassifierHead(nn.Module):
    """
    Discriminative MLP head for edge scoring.
    Takes concatenated (h_i, h_j) embeddings and predicts edge probability.
    Used in the supervised training phase and as a complementary signal.
    """

    def __init__(self, emb_dim: int = 256, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        H: torch.Tensor,          # (N, emb_dim)
        edge_index: torch.Tensor, # (2, E) edges to score
    ) -> torch.Tensor:
        """Returns edge logits of shape (E,)."""
        src, dst = edge_index
        h_src = H[src]                         # (E, emb_dim)
        h_dst = H[dst]                         # (E, emb_dim)
        h_edge = torch.cat([h_src, h_dst], dim=-1)  # (E, emb_dim*2)
        return self.mlp(h_edge).squeeze(-1)    # (E,)


class CausalDiffGRN(nn.Module):
    """
    Full CausalDiffGRN model.

    Forward pass returns a dict of loss components during training.
    At inference time, call .predict_grn() to obtain the predicted
    adjacency matrix.

    Args:
        num_genes:      Number of genes N.
        encoder_cfg:    Dict of GCTEncoder kwargs.
        diffusion_cfg:  Dict of GRNDiffusion kwargs.
        causal_cfg:     Dict of CausalLoss kwargs.
    """

    def __init__(
        self,
        num_genes: int,
        encoder_cfg: dict | None = None,
        diffusion_cfg: dict | None = None,
        causal_cfg: dict | None = None,
    ):
        super().__init__()
        self.num_genes = num_genes

        encoder_cfg = encoder_cfg or {}
        diffusion_cfg = diffusion_cfg or {}
        causal_cfg = causal_cfg or {}

        emb_dim = encoder_cfg.get("output_dim", 256)

        self.encoder = GCTEncoder(**encoder_cfg)
        self.diffusion = GRNDiffusion(
            num_genes=num_genes,
            gene_emb_dim=emb_dim,
            **diffusion_cfg,
        )
        self.edge_head = EdgeClassifierHead(emb_dim=emb_dim)
        self.causal_loss_fn = CausalLoss(**causal_cfg)

        # Learnable adjacency logits (used as the denoising target baseline)
        self.adj_logits = nn.Parameter(
            torch.zeros(num_genes, num_genes)
        )

    def forward(
        self,
        data: Data,
        lambda_diffusion: float = 1.0,
        lambda_causal: float = 0.5,
        lambda_supervised: float = 1.0,
        compute_diffusion: bool = True,
        compute_causal: bool = False,
    ) -> dict[str, torch.Tensor]:
        """
        Training forward pass.

        Args:
            data:               PyG Data object with x, edge_index,
                                pos_edge_index, neg_edge_index.
            lambda_*:           Loss weight scalars (from curriculum).
            compute_diffusion:  Whether to compute diffusion loss.
            compute_causal:     Whether to compute causal loss.

        Returns:
            Dict with keys: total_loss, loss_supervised, loss_diffusion,
                            loss_causal, h_val.
        """
        # ── GCT encoding ────────────────────────────────────────────────────
        H = self.encoder(data.x, data.edge_index)  # (N, emb_dim)

        losses = {}
        total = torch.tensor(0.0, device=data.x.device)

        # ── Supervised TF–target loss ────────────────────────────────────────
        if hasattr(data, "pos_edge_index") and lambda_supervised > 0:
            pos_ei = data.pos_edge_index
            neg_ei = data.neg_edge_index

            pos_logits = self.edge_head(H, pos_ei)
            neg_logits = self.edge_head(H, neg_ei)

            pos_labels = torch.ones_like(pos_logits)
            neg_labels = torch.zeros_like(neg_logits)

            logits = torch.cat([pos_logits, neg_logits])
            labels = torch.cat([pos_labels, neg_labels])
            loss_sup = F.binary_cross_entropy_with_logits(logits, labels)

            losses["loss_supervised"] = loss_sup
            total = total + lambda_supervised * loss_sup

        # ── Diffusion loss ───────────────────────────────────────────────────
        if compute_diffusion and lambda_diffusion > 0:
            # Build target adjacency from pos edges (sparse, on-device)
            N = self.num_genes
            a0 = torch.zeros(N * N, device=data.x.device)
            if hasattr(data, "pos_edge_index"):
                src, dst = data.pos_edge_index
                flat_idx = src * N + dst
                a0[flat_idx] = 1.0

            loss_diff = self.diffusion.p_losses(a0, H)
            losses["loss_diffusion"] = loss_diff
            total = total + lambda_diffusion * loss_diff

        # ── Causal acyclicity loss ───────────────────────────────────────────
        if compute_causal and lambda_causal > 0:
            W = torch.sigmoid(self.adj_logits)
            loss_causal, h_val = self.causal_loss_fn(W)
            losses["loss_causal"] = loss_causal
            losses["h_val"] = torch.tensor(h_val)
            total = total + lambda_causal * loss_causal
        else:
            losses["h_val"] = torch.tensor(0.0)

        losses["total_loss"] = total
        return losses

    @torch.no_grad()
    def predict_grn(
        self,
        data: Data,
        n_samples: int = 10,
        threshold: float | None = None,
    ) -> torch.Tensor:
        """
        Predict the weighted GRN adjacency matrix.

        Combines:
          1. Diffusion samples (ensemble mean)
          2. Edge classifier scores

        Args:
            data:       PyG Data object with x and edge_index.
            n_samples:  Number of diffusion samples to ensemble.
            threshold:  If provided, binarize the output.

        Returns:
            (N, N) adjacency matrix (float, [0, 1]).
        """
        self.eval()
        H = self.encoder(data.x, data.edge_index)

        # Ensemble diffusion samples
        diff_samples = [
            self.diffusion.sample(H) for _ in range(n_samples)
        ]
        adj_diff = torch.stack(diff_samples).mean(0)  # (N, N)
        adj_diff = torch.sigmoid(adj_diff)

        # Edge classifier on all possible edges (full adjacency)
        N = self.num_genes
        src = torch.arange(N, device=data.x.device).repeat_interleave(N)
        dst = torch.arange(N, device=data.x.device).repeat(N)
        all_edges = torch.stack([src, dst])

        # Remove self-loops
        mask = src != dst
        all_edges = all_edges[:, mask]

        edge_logits = self.edge_head(H, all_edges)
        edge_probs = torch.sigmoid(edge_logits)

        adj_cls = torch.zeros(N, N, device=data.x.device)
        adj_cls[all_edges[0], all_edges[1]] = edge_probs

        # Combine: weighted average of diffusion and classifier
        adj = 0.5 * adj_diff + 0.5 * adj_cls

        # Zero self-loops
        adj.fill_diagonal_(0.0)

        if threshold is not None:
            adj = (adj >= threshold).float()

        return adj
