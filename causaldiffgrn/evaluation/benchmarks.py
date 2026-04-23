"""
benchmarks.py

Benchmark comparison utilities for CausalDiffGRN.

Implements wrappers to run baseline GRN methods on the same data splits
used for CausalDiffGRN evaluation, enabling fair comparison.

Supported baselines:
  - GENIE3     (random forest feature importance)
  - GRNBoost2  (gradient boosting)
  - Correlation (Pearson, Spearman — simplest baselines)

SCENIC+ and DAZZLE require their own environments and are invoked via
subprocess wrappers with instructions in docs/architecture.md.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from causaldiffgrn.evaluation.metrics import evaluate_grn, GRNMetrics

logger = logging.getLogger(__name__)


def run_genie3(
    expression: np.ndarray,   # (N, D) log-normalized, genes × cells
    tf_mask: np.ndarray,      # (N,) bool
    gene_names: list[str],
    n_trees: int = 1000,
    n_jobs: int = -1,
) -> np.ndarray:
    """
    Run GENIE3 on expression data and return an (N, N) importance score matrix.

    GENIE3 treats GRN inference as a regression problem: for each target gene,
    train a random forest to predict its expression from all TF genes, then
    use feature importances as edge weights.

    Args:
        expression: (N, D) expression matrix (genes as rows).
        tf_mask:    (N,) boolean — which genes are TFs (regulators).
        gene_names: List of N gene symbols.
        n_trees:    Number of trees per random forest.
        n_jobs:     Parallel jobs (-1 = all cores).

    Returns:
        (N, N) importance matrix (row = source TF, col = target gene).
    """
    try:
        from sklearn.ensemble import RandomForestRegressor
    except ImportError:
        raise ImportError("scikit-learn required for GENIE3: pip install scikit-learn")

    N, D = expression.shape
    tf_indices = np.where(tf_mask)[0]

    if len(tf_indices) == 0:
        logger.warning("No TF genes found. Using all genes as potential regulators.")
        tf_indices = np.arange(N)

    importance_matrix = np.zeros((N, N), dtype=np.float32)
    X_tf = expression[tf_indices, :].T   # (D, num_TFs)

    logger.info(f"Running GENIE3: {N} targets × {len(tf_indices)} regulators, {n_trees} trees.")

    for j in range(N):
        y = expression[j, :]   # (D,)

        # Remove the target gene from regulator set if it's also a TF
        regulator_mask = np.ones(len(tf_indices), dtype=bool)
        for k, tf_idx in enumerate(tf_indices):
            if tf_idx == j:
                regulator_mask[k] = False

        X = X_tf[:, regulator_mask]
        active_tf_indices = tf_indices[regulator_mask]

        if X.shape[1] == 0:
            continue

        rf = RandomForestRegressor(
            n_estimators=n_trees,
            n_jobs=n_jobs,
            random_state=42,
        )
        rf.fit(X, y)

        importances = rf.feature_importances_
        for k, tf_idx in enumerate(active_tf_indices):
            importance_matrix[tf_idx, j] = importances[k]

    logger.info("GENIE3 complete.")
    return importance_matrix


def run_grnboost2(
    expression: np.ndarray,
    tf_mask: np.ndarray,
    gene_names: list[str],
) -> np.ndarray:
    """
    Run GRNBoost2 (arboreto) on expression data.

    Requires: pip install arboreto

    Returns (N, N) importance matrix.
    """
    try:
        from arboreto.algo import grnboost2
        import pandas as pd
    except ImportError:
        raise ImportError(
            "arboreto required for GRNBoost2: pip install arboreto"
        )

    N = len(gene_names)
    tf_names = [gene_names[i] for i in range(N) if tf_mask[i]]

    # arboreto expects a DataFrame of shape (cells, genes)
    expr_df = pd.DataFrame(expression.T, columns=gene_names)

    logger.info(f"Running GRNBoost2: {N} genes, {len(tf_names)} TFs.")
    network = grnboost2(expression_data=expr_df, tf_names=tf_names)

    importance_matrix = np.zeros((N, N), dtype=np.float32)
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}

    for _, row in network.iterrows():
        src = row.get("TF") or row.iloc[0]
        dst = row.get("target") or row.iloc[1]
        weight = row.get("importance") or row.iloc[2]
        if src in gene_to_idx and dst in gene_to_idx:
            importance_matrix[gene_to_idx[src], gene_to_idx[dst]] = float(weight)

    logger.info("GRNBoost2 complete.")
    return importance_matrix


def run_correlation_baseline(
    expression: np.ndarray,
    method: str = "pearson",
    tf_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Compute pairwise correlation as a simple baseline GRN.

    Args:
        expression: (N, D) expression matrix.
        method:     'pearson' or 'spearman'.
        tf_mask:    If provided, zero out rows for non-TF genes.

    Returns:
        (N, N) correlation matrix with values in [0, 1]
        (absolute correlation, rescaled).
    """
    from scipy.stats import spearmanr

    N = expression.shape[0]

    if method == "pearson":
        corr = np.corrcoef(expression)
    elif method == "spearman":
        corr, _ = spearmanr(expression.T)
        if corr.ndim == 0:
            corr = np.array([[1.0]])
    else:
        raise ValueError(f"Unknown method: {method}")

    # Use absolute value as undirected importance score
    adj = np.abs(corr).astype(np.float32)
    np.fill_diagonal(adj, 0)

    if tf_mask is not None:
        non_tf = ~tf_mask
        adj[non_tf, :] = 0.0

    return adj


def benchmark_all_baselines(
    expression: np.ndarray,
    tf_mask: np.ndarray,
    gene_names: list[str],
    true_pos_edges: np.ndarray,
    true_neg_edges: np.ndarray,
    run_genie3_flag: bool = True,
    run_grnboost2_flag: bool = False,
) -> dict[str, GRNMetrics]:
    """
    Run all available baseline methods and return a dict of GRNMetrics.

    Args:
        expression:         (N, D) expression matrix.
        tf_mask:            (N,) TF boolean mask.
        gene_names:         List of N gene symbols.
        true_pos_edges:     (2, P) ground-truth positive edges.
        true_neg_edges:     (2, Q) sampled negative edges.
        run_genie3_flag:    Whether to run GENIE3.
        run_grnboost2_flag: Whether to run GRNBoost2 (requires arboreto).

    Returns:
        Dict mapping method name → GRNMetrics.
    """
    results: dict[str, GRNMetrics] = {}

    # Correlation baselines (fast, no extra deps)
    for method in ["pearson", "spearman"]:
        logger.info(f"Running {method} correlation baseline...")
        adj = run_correlation_baseline(expression, method=method, tf_mask=tf_mask)
        metrics = evaluate_grn(adj, true_pos_edges, true_neg_edges)
        results[f"correlation_{method}"] = metrics
        logger.info(f"  {method}: AUROC={metrics.auroc:.4f}, AUPRC={metrics.auprc:.4f}")

    # GENIE3
    if run_genie3_flag:
        try:
            logger.info("Running GENIE3...")
            adj = run_genie3(expression, tf_mask, gene_names)
            metrics = evaluate_grn(adj, true_pos_edges, true_neg_edges)
            results["genie3"] = metrics
            logger.info(f"  GENIE3: AUROC={metrics.auroc:.4f}, AUPRC={metrics.auprc:.4f}")
        except Exception as e:
            logger.error(f"GENIE3 failed: {e}")

    # GRNBoost2
    if run_grnboost2_flag:
        try:
            logger.info("Running GRNBoost2...")
            adj = run_grnboost2(expression, tf_mask, gene_names)
            metrics = evaluate_grn(adj, true_pos_edges, true_neg_edges)
            results["grnboost2"] = metrics
            logger.info(f"  GRNBoost2: AUROC={metrics.auroc:.4f}, AUPRC={metrics.auprc:.4f}")
        except Exception as e:
            logger.error(f"GRNBoost2 failed: {e}")

    return results
