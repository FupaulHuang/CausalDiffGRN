"""
feature_encoder.py

Constructs the (N, K) node feature matrix for the gene graph from
multiple data sources: expression statistics, TF annotations,
chromatin accessibility, pathway embeddings, and gene identity embeddings.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import scipy.sparse as sp

logger = logging.getLogger(__name__)

# Expected total feature dimension given default config
DEFAULT_FEATURE_DIM = 196  # 1+1+1+1+64+128 = 196


def build_node_features(
    expression: np.ndarray,                     # (N, D) log-normalized
    tf_mask: np.ndarray,                        # (N,) bool
    gene_names: list[str],
    chromatin_scores: Optional[np.ndarray] = None,      # (N,) float or None
    pathway_embeddings: Optional[np.ndarray] = None,    # (N, 64) or None
    gene_embeddings: Optional[np.ndarray] = None,       # (N, 128) or None
    spectral_encoding: Optional[np.ndarray] = None,     # (N, 16) or None
    pathway_dim: int = 64,
    gene_emb_dim: int = 128,
    spectral_k: int = 16,
) -> np.ndarray:
    """
    Assemble the full node feature matrix F ∈ R^{N × K}.

    Feature layout:
        [expr_mean | expr_std | tf_flag | chrom | pathway_emb | gene_emb]

    Missing optional features are replaced with zero vectors of the
    appropriate dimension, maintaining a fixed feature dimension.

    Args:
        expression:         (N, D) log-normalized expression matrix.
        tf_mask:            (N,) boolean TF indicator.
        gene_names:         List of N gene symbols.
        chromatin_scores:   (N,) chromatin accessibility signal (optional).
        pathway_embeddings: (N, pathway_dim) pathway context (optional).
        gene_embeddings:    (N, gene_emb_dim) Gene2Vec / scGPT (optional).
        spectral_encoding:  (N, spectral_k) Laplacian eigenvectors (optional).
        pathway_dim:        Expected pathway embedding dimension.
        gene_emb_dim:       Expected gene embedding dimension.
        spectral_k:         Expected spectral encoding dimension.

    Returns:
        (N, K) float32 feature matrix.
    """
    N = len(gene_names)
    parts: list[np.ndarray] = []

    # ── Expression statistics ─────────────────────────────────────────────
    expr_mean = expression.mean(axis=1, keepdims=True).astype(np.float32)
    expr_std = expression.std(axis=1, keepdims=True).astype(np.float32) + 1e-8
    parts.append(expr_mean)   # (N, 1)
    parts.append(expr_std)    # (N, 1)

    # ── TF indicator ──────────────────────────────────────────────────────
    tf_feat = tf_mask.astype(np.float32).reshape(N, 1)
    parts.append(tf_feat)     # (N, 1)

    # ── Chromatin accessibility ───────────────────────────────────────────
    if chromatin_scores is not None:
        chrom = chromatin_scores.astype(np.float32).reshape(N, 1)
    else:
        logger.debug("chromatin_scores not provided; using zeros.")
        chrom = np.zeros((N, 1), dtype=np.float32)
    parts.append(chrom)       # (N, 1)

    # ── Pathway embeddings ────────────────────────────────────────────────
    if pathway_embeddings is not None:
        assert pathway_embeddings.shape == (N, pathway_dim), (
            f"pathway_embeddings shape mismatch: "
            f"expected ({N}, {pathway_dim}), got {pathway_embeddings.shape}"
        )
        path_emb = pathway_embeddings.astype(np.float32)
    else:
        logger.debug("pathway_embeddings not provided; using zeros.")
        path_emb = np.zeros((N, pathway_dim), dtype=np.float32)
    parts.append(path_emb)    # (N, pathway_dim)

    # ── Gene identity embeddings ──────────────────────────────────────────
    if gene_embeddings is not None:
        assert gene_embeddings.shape == (N, gene_emb_dim), (
            f"gene_embeddings shape mismatch: "
            f"expected ({N}, {gene_emb_dim}), got {gene_embeddings.shape}"
        )
        gene_emb = gene_embeddings.astype(np.float32)
    else:
        logger.debug("gene_embeddings not provided; using zeros.")
        gene_emb = np.zeros((N, gene_emb_dim), dtype=np.float32)
    parts.append(gene_emb)    # (N, gene_emb_dim)

    features = np.concatenate(parts, axis=1)  # (N, K)

    K = features.shape[1]
    expected_K = 1 + 1 + 1 + 1 + pathway_dim + gene_emb_dim
    assert K == expected_K, (
        f"Feature dimension mismatch: got {K}, expected {expected_K}."
    )

    logger.info(f"Node feature matrix built: shape={features.shape}")
    return features


def compute_chromatin_scores(
    chip_seq_matrix: sp.spmatrix,   # (num_TFs, N) TF-binding matrix
    gene_idx: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Aggregate TF binding signals across all TFs to produce a per-gene
    chromatin accessibility proxy score.

    Args:
        chip_seq_matrix: Sparse (num_TFs, N) matrix where entry (t, g) = 1
                         if TF t has a ChIP-seq peak near gene g's TSS.
        gene_idx:        Subset of gene indices to return (default: all).

    Returns:
        (N,) float32 array of aggregated binding scores.
    """
    # Sum over TF axis: genes bound by more TFs get higher scores
    scores = np.asarray(chip_seq_matrix.sum(axis=0)).flatten().astype(np.float32)

    # Log-normalize to reduce dynamic range
    scores = np.log1p(scores)

    # Min-max normalize to [0, 1]
    s_min, s_max = scores.min(), scores.max()
    if s_max > s_min:
        scores = (scores - s_min) / (s_max - s_min)

    if gene_idx is not None:
        scores = scores[gene_idx]

    return scores


def load_pathway_embeddings(
    gene_names: list[str],
    embedding_path: str | Path,
    dim: int = 64,
) -> np.ndarray:
    """
    Load pre-computed pathway embeddings for each gene.

    The embedding file should be an NPZ with keys:
      - 'gene_names': (M,) array of gene symbols
      - 'embeddings': (M, dim) float32 embedding matrix

    Genes not found in the embedding file receive zero vectors.

    Args:
        gene_names:      List of N gene symbols for the current graph.
        embedding_path:  Path to the NPZ embedding file.
        dim:             Expected embedding dimension.

    Returns:
        (N, dim) float32 embedding matrix.
    """
    data = np.load(str(embedding_path), allow_pickle=True)
    emb_genes = list(data["gene_names"])
    emb_matrix = data["embeddings"].astype(np.float32)

    gene_to_idx = {g: i for i, g in enumerate(emb_genes)}
    N = len(gene_names)
    out = np.zeros((N, dim), dtype=np.float32)

    found = 0
    for i, gene in enumerate(gene_names):
        if gene in gene_to_idx:
            out[i] = emb_matrix[gene_to_idx[gene]]
            found += 1

    coverage = found / N * 100
    if coverage < 50:
        logger.warning(
            f"Low pathway embedding coverage: {found}/{N} genes ({coverage:.1f}%). "
            "Consider updating the embedding file or checking gene name conventions."
        )
    else:
        logger.info(f"Pathway embeddings loaded: {found}/{N} genes ({coverage:.1f}% coverage).")

    return out


def compute_spectral_encoding(
    edge_index: np.ndarray,   # (2, E)
    num_nodes: int,
    k: int = 16,
) -> np.ndarray:
    """
    Compute the first k Laplacian eigenvectors for use as structural
    positional encodings.

    Args:
        edge_index: (2, E) edge index array.
        num_nodes:  Number of nodes N.
        k:          Number of eigenvectors to compute.

    Returns:
        (N, k) float32 matrix of Laplacian eigenvectors.
    """
    try:
        from scipy.sparse.linalg import eigsh
        from scipy.sparse import csr_matrix
    except ImportError:
        logger.warning("scipy not available; spectral encoding set to zeros.")
        return np.zeros((num_nodes, k), dtype=np.float32)

    # Build symmetric adjacency matrix
    src, dst = edge_index
    data_vals = np.ones(len(src), dtype=np.float32)
    A = csr_matrix((data_vals, (src, dst)), shape=(num_nodes, num_nodes))
    A = (A + A.T) / 2  # symmetrize

    # Normalized Laplacian: L = I - D^{-1/2} A D^{-1/2}
    degrees = np.asarray(A.sum(axis=1)).flatten()
    degrees = np.where(degrees == 0, 1.0, degrees)
    D_inv_sqrt = sp.diags(1.0 / np.sqrt(degrees))
    L = sp.eye(num_nodes) - D_inv_sqrt @ A @ D_inv_sqrt

    k_actual = min(k, num_nodes - 2)
    try:
        eigenvalues, eigenvectors = eigsh(L, k=k_actual, which="SM", tol=1e-3)
    except Exception as e:
        logger.warning(f"Spectral encoding failed: {e}. Using zeros.")
        return np.zeros((num_nodes, k), dtype=np.float32)

    enc = np.zeros((num_nodes, k), dtype=np.float32)
    enc[:, :k_actual] = eigenvectors.astype(np.float32)
    return enc
