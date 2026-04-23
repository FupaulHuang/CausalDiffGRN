"""
causal_module.py

Causal structure module for CausalDiffGRN.

Provides:
  - NOTEARS acyclicity constraint h(W) and its gradient.
  - Augmented Lagrangian loss term for soft DAG enforcement.
  - LiNGAM-based causal order initialization (offline, pre-training).
  - Granger causality scoring (for pseudo-time ordered data).
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ── NOTEARS acyclicity constraint ─────────────────────────────────────────────

def notears_h(W: torch.Tensor) -> torch.Tensor:
    """
    Compute the NOTEARS acyclicity constraint h(W).

    h(W) = tr(e^{W ∘ W}) - d

    h(W) = 0  ⟺  W encodes a DAG.

    Args:
        W: (N, N) adjacency matrix (can be real-valued).

    Returns:
        Scalar tensor h(W).
    """
    d = W.shape[0]
    WW = W * W                             # element-wise square
    # Matrix exponential via torch.linalg.matrix_exp
    exp_WW = torch.linalg.matrix_exp(WW)
    h = exp_WW.trace() - d
    return h


def notears_h_grad(W: torch.Tensor) -> torch.Tensor:
    """
    Gradient of h(W) w.r.t. W.

    ∂h/∂W = (e^{W ∘ W})^T ∘ 2W

    Useful for explicit gradient computation outside autograd.
    """
    WW = W * W
    exp_WW = torch.linalg.matrix_exp(WW)
    grad = exp_WW.T * (2 * W)
    return grad


# ── Augmented Lagrangian causal loss ─────────────────────────────────────────

class CausalLoss(nn.Module):
    """
    Augmented Lagrangian penalty enforcing the NOTEARS DAG constraint.

    L_causal = (ρ/2) * h(W)^2 + α * h(W)

    Multipliers ρ and α are updated externally by the Trainer via
    update_multipliers() after each epoch.
    """

    def __init__(
        self,
        rho_init: float = 1.0,
        alpha_init: float = 0.0,
        rho_max: float = 1e10,
        h_tolerance: float = 1e-8,
    ):
        super().__init__()
        self.rho = rho_init
        self.alpha = alpha_init
        self.rho_max = rho_max
        self.h_tolerance = h_tolerance
        self._h_prev: float | None = None

    def forward(self, W: torch.Tensor) -> tuple[torch.Tensor, float]:
        """
        Compute the augmented Lagrangian causal loss.

        Args:
            W: (N, N) predicted adjacency matrix.

        Returns:
            (loss, h_val) — loss scalar and current h(W) value.
        """
        h = notears_h(W)
        h_val = h.item()
        loss = (self.rho / 2) * h ** 2 + self.alpha * h
        return loss, h_val

    def update_multipliers(self, h_val: float) -> None:
        """
        Update Lagrangian multipliers based on current h(W).
        Should be called at the end of each epoch.
        """
        self.alpha = self.alpha + self.rho * h_val
        if self._h_prev is not None and h_val > 0.25 * self._h_prev:
            self.rho = min(self.rho * 10, self.rho_max)
        self._h_prev = h_val
        logger.debug(f"Causal multipliers updated: ρ={self.rho:.2e}, α={self.alpha:.4f}, h={h_val:.6f}")

    @property
    def converged(self) -> bool:
        """True if the DAG constraint is approximately satisfied."""
        return self._h_prev is not None and abs(self._h_prev) < self.h_tolerance


# ── LiNGAM causal order initialization ───────────────────────────────────────

def estimate_causal_order_lingam(
    expression: np.ndarray,
    max_genes: int = 2000,
    random_state: int = 42,
) -> Optional[list[int]]:
    """
    Estimate a causal ordering of genes using ICA-LiNGAM.

    This is a one-time offline computation run before training.
    The result is stored as a structural prior used to bias the
    diffusion model toward correctly oriented edges.

    Args:
        expression: (N, D) log-normalized expression matrix.
        max_genes:  Maximum N for which LiNGAM is feasible.
        random_state: Random seed for reproducibility.

    Returns:
        Estimated causal order as a list of gene indices (topological sort),
        or None if LiNGAM is not available or N > max_genes.
    """
    N = expression.shape[0]
    if N > max_genes:
        logger.warning(
            f"LiNGAM skipped: N={N} > max_genes={max_genes}. "
            "Use DAGMA or NOTEARS-MLP for large gene sets."
        )
        return None

    try:
        import lingam
    except ImportError:
        logger.warning("lingam package not installed. Run: pip install lingam")
        return None

    logger.info(f"Running ICA-LiNGAM on {N} genes × {expression.shape[1]} samples...")
    model = lingam.ICALiNGAM(random_state=random_state, max_iter=1000)
    try:
        model.fit(expression.T)          # lingam expects (samples, genes)
        causal_order = model.causal_order_
        logger.info(f"LiNGAM causal order estimated: {causal_order[:10]}... (truncated)")
        return list(causal_order)
    except Exception as e:
        logger.error(f"LiNGAM failed: {e}")
        return None


def causal_order_to_mask(
    causal_order: list[int],
    N: int,
) -> torch.Tensor:
    """
    Convert a causal ordering to a lower-triangular mask M where
    M[i, j] = 1 means gene i can regulate gene j (i precedes j in order).

    Args:
        causal_order: List of gene indices in causal order (cause → effect).
        N: Number of genes.

    Returns:
        (N, N) binary mask tensor.
    """
    mask = torch.zeros(N, N, dtype=torch.float)
    for pos_i, gene_i in enumerate(causal_order):
        for pos_j, gene_j in enumerate(causal_order):
            if pos_i < pos_j:          # i precedes j → i can regulate j
                mask[gene_i, gene_j] = 1.0
    return mask


# ── Granger causality scoring ─────────────────────────────────────────────────

def granger_edge_scores(
    expression_pseudotime: np.ndarray,
    lag: int = 1,
    max_genes: int = 500,
) -> Optional[np.ndarray]:
    """
    Compute pairwise Granger causality scores from pseudo-time ordered data.

    Fits a VAR(lag) model and returns F-statistic scores as a directional
    prior: score[i, j] > 0 suggests gene i Granger-causes gene j.

    Args:
        expression_pseudotime: (T, N) expression matrix sorted by pseudo-time.
        lag: VAR model lag order.
        max_genes: Skip computation if N > this.

    Returns:
        (N, N) score matrix, or None if skipped.
    """
    T, N = expression_pseudotime.shape
    if N > max_genes:
        logger.warning(f"Granger causality skipped: N={N} > max_genes={max_genes}.")
        return None

    try:
        from statsmodels.tsa.stattools import grangercausalitytests
    except ImportError:
        logger.warning("statsmodels not installed. Run: pip install statsmodels")
        return None

    scores = np.zeros((N, N), dtype=np.float32)
    logger.info(f"Computing pairwise Granger scores for {N} genes...")

    for j in range(N):
        for i in range(N):
            if i == j:
                continue
            data = np.column_stack([
                expression_pseudotime[:, j],
                expression_pseudotime[:, i],
            ])
            try:
                result = grangercausalitytests(data, maxlag=lag, verbose=False)
                # Use F-test p-value as score (inverted: low p → high score)
                p_val = result[lag][0]["ssr_ftest"][1]
                scores[i, j] = max(0.0, 1.0 - p_val)
            except Exception:
                pass

    return scores
