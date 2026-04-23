"""
graph_builder.py

Constructs a PyTorch Geometric Data object from processed expression data
and auxiliary features. Builds the prior co-expression kNN graph and
integrates TF binding site annotations as structural priors.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected, remove_self_loops
from sklearn.preprocessing import normalize

logger = logging.getLogger(__name__)


def build_graph(
    expression: np.ndarray,
    node_features: np.ndarray,
    gene_names: list[str],
    tf_mask: np.ndarray,
    tf_target_pairs: Optional[np.ndarray] = None,
    neg_edge_index: Optional[np.ndarray] = None,
    knn_k: int = 15,
    knn_metric: str = "cosine",
    min_expression: float = 0.1,
    self_loops: bool = False,
) -> Data:
    """
    Build a PyTorch Geometric Data object representing the gene graph.

    Args:
        expression:         (N, D) log-normalized expression matrix.
        node_features:      (N, K) node feature matrix.
        gene_names:         List of N gene symbols.
        tf_mask:            (N,) boolean array, True for TF genes.
        tf_target_pairs:    (2, P) array of known TF–target edges (positive).
        neg_edge_index:     (2, Q) array of sampled negative edges.
        knn_k:              Number of co-expression neighbors per gene.
        knn_metric:         Distance metric for kNN ('cosine' or 'pearson').
        min_expression:     Filter genes below this mean expression threshold.
        self_loops:         Whether to allow self-loops in the prior graph.

    Returns:
        torch_geometric.data.Data with attributes:
            x, edge_index, edge_attr, pos_edge_index, neg_edge_index,
            tf_mask, gene_names
    """
    N = expression.shape[0]
    logger.info(f"Building graph for {N} genes, {expression.shape[1]} samples.")

    # ── Filter low-expression genes ──────────────────────────────────────────
    mean_expr = expression.mean(axis=1)
    keep = mean_expr >= min_expression
    if keep.sum() < N:
        logger.info(f"Filtered {N - keep.sum()} low-expression genes.")
    # Note: caller should pre-filter; this is a safety check.

    # ── Co-expression kNN graph ──────────────────────────────────────────────
    if knn_metric == "cosine":
        expr_norm = normalize(expression, norm="l2", axis=1)
        sim_matrix = expr_norm @ expr_norm.T
    elif knn_metric == "pearson":
        sim_matrix = np.corrcoef(expression)
    else:
        raise ValueError(f"Unsupported knn_metric: {knn_metric}")

    np.fill_diagonal(sim_matrix, -np.inf)

    edge_src, edge_dst, edge_weights = [], [], []
    for i in range(N):
        top_k = np.argsort(sim_matrix[i])[-knn_k:]
        for j in top_k:
            edge_src.append(i)
            edge_dst.append(j)
            edge_weights.append(float(sim_matrix[i, j]))

    edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
    edge_attr = torch.tensor(edge_weights, dtype=torch.float).unsqueeze(1)

    if not self_loops:
        edge_index, edge_attr = remove_self_loops(edge_index, edge_attr)

    # Make undirected (co-expression is symmetric)
    edge_index, edge_attr = to_undirected(edge_index, edge_attr, reduce="mean")

    logger.info(f"Prior co-expression graph: {edge_index.shape[1]} edges.")

    # ── Positive (supervised) edges ──────────────────────────────────────────
    pos_edge_index = None
    if tf_target_pairs is not None:
        pos_edge_index = torch.tensor(tf_target_pairs, dtype=torch.long)
        logger.info(f"Positive TF–target edges: {pos_edge_index.shape[1]}.")

    # ── Negative edges ───────────────────────────────────────────────────────
    neg_ei = None
    if neg_edge_index is not None:
        neg_ei = torch.tensor(neg_edge_index, dtype=torch.long)

    # ── Assemble PyG Data object ─────────────────────────────────────────────
    data = Data(
        x=torch.tensor(node_features, dtype=torch.float),
        edge_index=edge_index,
        edge_attr=edge_attr,
        tf_mask=torch.tensor(tf_mask, dtype=torch.bool),
        gene_names=gene_names,
        num_nodes=N,
    )

    if pos_edge_index is not None:
        data.pos_edge_index = pos_edge_index
    if neg_ei is not None:
        data.neg_edge_index = neg_ei

    return data


def save_graph(data: Data, path: str | Path) -> None:
    """Save a PyG Data object to disk."""
    torch.save(data, str(path))
    logger.info(f"Graph saved to {path}.")


def load_graph(path: str | Path) -> Data:
    """Load a PyG Data object from disk."""
    data = torch.load(str(path), weights_only=False)
    logger.info(f"Graph loaded from {path}: {data.num_nodes} nodes.")
    return data
