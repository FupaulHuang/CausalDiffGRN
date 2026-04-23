"""
metrics.py

Evaluation metrics for GRN inference.

Implements:
  - AUROC and AUPRC (standard GRN benchmarks)
  - Early precision at k (EP@k)
  - Causal accuracy (fraction of correctly oriented edges)
  - Structural Hamming distance (SHD)
  - F1 score at optimal threshold
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import torch

try:
    from sklearn.metrics import (
        roc_auc_score,
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
    )
except ImportError:
    raise ImportError("scikit-learn is required: pip install scikit-learn")


@dataclass
class GRNMetrics:
    """Container for all GRN evaluation metrics."""
    auroc: float = 0.0
    auprc: float = 0.0
    early_precision_50: float = 0.0
    early_precision_100: float = 0.0
    causal_accuracy: float | None = None
    shd: int | None = None
    f1: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    threshold_used: float = 0.5

    def __str__(self) -> str:
        lines = [
            f"AUROC:              {self.auroc:.4f}",
            f"AUPRC:              {self.auprc:.4f}",
            f"EP@50:              {self.early_precision_50:.4f}",
            f"EP@100:             {self.early_precision_100:.4f}",
            f"F1:                 {self.f1:.4f}",
            f"Precision:          {self.precision:.4f}",
            f"Recall:             {self.recall:.4f}",
        ]
        if self.causal_accuracy is not None:
            lines.append(f"Causal accuracy:    {self.causal_accuracy:.4f}")
        if self.shd is not None:
            lines.append(f"SHD:                {self.shd}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "auroc": self.auroc,
            "auprc": self.auprc,
            "ep_50": self.early_precision_50,
            "ep_100": self.early_precision_100,
            "f1": self.f1,
            "precision": self.precision,
            "recall": self.recall,
            "causal_accuracy": self.causal_accuracy,
            "shd": self.shd,
        }


def evaluate_grn(
    pred_adj: np.ndarray | torch.Tensor,
    true_pos_edges: np.ndarray,
    true_neg_edges: np.ndarray,
    true_directed_adj: np.ndarray | None = None,
    threshold: float | str = "optimal",
) -> GRNMetrics:
    """
    Evaluate a predicted GRN adjacency matrix against ground truth.

    Args:
        pred_adj:           (N, N) predicted edge weight/probability matrix.
        true_pos_edges:     (2, P) true positive edge indices.
        true_neg_edges:     (2, Q) true negative edge indices.
        true_directed_adj:  (N, N) optional ground-truth directed adjacency
                            for causal accuracy / SHD computation.
        threshold:          'optimal' (AUROC-optimal), 'f1' (F1-optimal),
                            or a float in [0, 1].

    Returns:
        GRNMetrics dataclass.
    """
    if torch.is_tensor(pred_adj):
        pred_adj = pred_adj.detach().cpu().numpy()

    # Extract scores and labels for positive and negative edges
    src_p, dst_p = true_pos_edges
    src_n, dst_n = true_neg_edges

    scores = np.concatenate([
        pred_adj[src_p, dst_p],
        pred_adj[src_n, dst_n],
    ])
    labels = np.concatenate([
        np.ones(len(src_p)),
        np.zeros(len(src_n)),
    ])

    # AUROC and AUPRC
    auroc = roc_auc_score(labels, scores)
    auprc = average_precision_score(labels, scores)

    # Early precision at k
    ep50 = _early_precision(pred_adj, true_pos_edges, k=50)
    ep100 = _early_precision(pred_adj, true_pos_edges, k=100)

    # Threshold selection
    if threshold == "optimal":
        thresh = _optimal_threshold_auroc(labels, scores)
    elif threshold == "f1":
        thresh = _optimal_threshold_f1(labels, scores)
    else:
        thresh = float(threshold)

    preds_binary = (scores >= thresh).astype(int)
    f1 = f1_score(labels, preds_binary, zero_division=0)
    prec = precision_score(labels, preds_binary, zero_division=0)
    rec = recall_score(labels, preds_binary, zero_division=0)

    # Causal accuracy and SHD (if ground truth directed adjacency provided)
    causal_acc = None
    shd = None
    if true_directed_adj is not None:
        pred_binary = (pred_adj >= thresh).astype(int)
        causal_acc = _causal_accuracy(pred_binary, true_directed_adj, true_pos_edges)
        shd = _structural_hamming_distance(pred_binary, true_directed_adj)

    return GRNMetrics(
        auroc=auroc,
        auprc=auprc,
        early_precision_50=ep50,
        early_precision_100=ep100,
        causal_accuracy=causal_acc,
        shd=shd,
        f1=f1,
        precision=prec,
        recall=rec,
        threshold_used=thresh,
    )


def _early_precision(
    pred_adj: np.ndarray,
    true_pos_edges: np.ndarray,
    k: int = 100,
) -> float:
    """
    Compute early precision: fraction of true positives among
    the top-k ranked predicted edges.
    """
    N = pred_adj.shape[0]
    # Flatten and sort
    flat_scores = pred_adj.flatten()
    top_k_flat = np.argsort(flat_scores)[-k:][::-1]

    src_top = top_k_flat // N
    dst_top = top_k_flat % N

    # Build set of true positive pairs
    true_set = set(zip(true_pos_edges[0], true_pos_edges[1]))
    hits = sum(1 for s, d in zip(src_top, dst_top) if (s, d) in true_set)
    return hits / k


def _optimal_threshold_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Find the threshold that maximizes Youden's J statistic (TPR - FPR)."""
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(labels, scores)
    j = tpr - fpr
    idx = np.argmax(j)
    return float(thresholds[idx])


def _optimal_threshold_f1(labels: np.ndarray, scores: np.ndarray) -> float:
    """Find the threshold that maximizes F1 score."""
    best_f1, best_thresh = 0.0, 0.5
    for thresh in np.linspace(0.01, 0.99, 99):
        preds = (scores >= thresh).astype(int)
        f = f1_score(labels, preds, zero_division=0)
        if f > best_f1:
            best_f1 = f
            best_thresh = thresh
    return best_thresh


def _causal_accuracy(
    pred_binary: np.ndarray,
    true_directed: np.ndarray,
    true_pos_edges: np.ndarray,
) -> float:
    """
    Causal accuracy: among predicted true-positive edges, what fraction
    have the correct direction?

    For each predicted edge (i→j) that is also a true positive:
      - Correct if true_directed[i,j] = 1
      - Reversed if true_directed[j,i] = 1
    """
    src_p, dst_p = true_pos_edges
    tp_mask = pred_binary[src_p, dst_p] == 1

    if tp_mask.sum() == 0:
        return 0.0

    src_tp = src_p[tp_mask]
    dst_tp = dst_p[tp_mask]

    correct = true_directed[src_tp, dst_tp].sum()
    return float(correct) / float(tp_mask.sum())


def _structural_hamming_distance(
    pred_binary: np.ndarray,
    true_directed: np.ndarray,
) -> int:
    """
    Structural Hamming Distance (SHD): number of edge insertions,
    deletions, and reversals to transform pred into true.

    Simplified version: counts all differing entries in the
    adjacency matrices.
    """
    diff = (pred_binary != true_directed.astype(int))
    return int(diff.sum())
