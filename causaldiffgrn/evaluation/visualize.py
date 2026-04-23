"""
visualize.py

Visualization utilities for predicted GRNs.

Provides:
  - plot_grn_network(): interactive pyvis network visualization
  - plot_adjacency_heatmap(): matplotlib heatmap of adjacency matrix
  - plot_degree_distribution(): in/out-degree histogram
  - plot_auroc_auprc_curves(): ROC and PR curves for evaluation
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.figure
import networkx as nx

logger = logging.getLogger(__name__)


def plot_grn_network(
    adj: np.ndarray,
    gene_names: list[str],
    tf_mask: Optional[np.ndarray] = None,
    threshold: float = 0.5,
    output_path: Optional[str | Path] = None,
    max_edges: int = 200,
    height: str = "600px",
    width: str = "100%",
) -> None:
    """
    Create an interactive pyvis network visualization of the predicted GRN.

    TF nodes are colored differently from target-only nodes.
    Edge thickness and color intensity correspond to edge weight.

    Args:
        adj:            (N, N) adjacency matrix.
        gene_names:     List of N gene symbols.
        tf_mask:        (N,) bool array for TF genes (optional).
        threshold:      Minimum edge weight to display.
        output_path:    HTML output path. If None, saves to 'grn_network.html'.
        max_edges:      Cap on number of edges to display (for readability).
        height, width:  pyvis canvas dimensions.
    """
    try:
        from pyvis.network import Network
    except ImportError:
        logger.error("pyvis not installed. Run: pip install pyvis")
        return

    N = len(gene_names)
    if tf_mask is None:
        tf_mask = np.zeros(N, dtype=bool)

    # Build networkx graph
    G = nx.DiGraph()
    for i, name in enumerate(gene_names):
        color = "#E06C75" if tf_mask[i] else "#98C379"
        G.add_node(name, color=color, shape="dot", size=15 if tf_mask[i] else 8)

    # Add edges above threshold (capped)
    edges = []
    for i in range(N):
        for j in range(N):
            if i != j and adj[i, j] >= threshold:
                edges.append((i, j, adj[i, j]))

    edges.sort(key=lambda x: x[2], reverse=True)
    edges = edges[:max_edges]

    for i, j, w in edges:
        opacity = max(0.2, min(1.0, w))
        color = f"rgba(97, 175, 239, {opacity:.2f})"
        G.add_edge(gene_names[i], gene_names[j], weight=w,
                   color=color, width=w * 3)

    net = Network(height=height, width=width, directed=True)
    net.from_nx(G)
    net.set_options("""
    {
      "edges": { "arrows": { "to": { "enabled": true, "scaleFactor": 0.5 } } },
      "physics": { "forceAtlas2Based": { "gravitationalConstant": -30 }, 
                   "solver": "forceAtlas2Based" }
    }
    """)

    out = str(output_path or "grn_network.html")
    net.save_graph(out)
    logger.info(f"GRN network saved to {out}.")


def plot_adjacency_heatmap(
    adj: np.ndarray,
    gene_names: Optional[list[str]] = None,
    title: str = "Predicted GRN Adjacency",
    output_path: Optional[str | Path] = None,
    figsize: tuple[int, int] = (10, 8),
    show_gene_labels: bool = True,
    max_labels: int = 50,
) -> matplotlib.figure.Figure:
    """
    Plot a heatmap of the adjacency matrix.

    Args:
        adj:            (N, N) adjacency matrix.
        gene_names:     Gene symbols for axis labels.
        title:          Plot title.
        output_path:    File path to save (PNG/PDF/SVG). Optional.
        figsize:        Figure size in inches.
        show_gene_labels: Whether to show gene names on axes.
        max_labels:     Maximum number of gene labels to show.

    Returns:
        matplotlib Figure object.
    """
    N = adj.shape[0]
    fig, ax = plt.subplots(figsize=figsize)

    im = ax.imshow(adj, cmap="Blues", aspect="auto", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label="Edge weight")

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Target gene", fontsize=11)
    ax.set_ylabel("Source gene (TF)", fontsize=11)

    if show_gene_labels and gene_names is not None and N <= max_labels:
        ax.set_xticks(range(N))
        ax.set_xticklabels(gene_names, rotation=90, fontsize=7)
        ax.set_yticks(range(N))
        ax.set_yticklabels(gene_names, fontsize=7)
    else:
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()

    if output_path:
        fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
        logger.info(f"Heatmap saved to {output_path}.")

    return fig


def plot_degree_distribution(
    adj: np.ndarray,
    gene_names: Optional[list[str]] = None,
    threshold: float = 0.5,
    output_path: Optional[str | Path] = None,
    figsize: tuple[int, int] = (10, 4),
) -> matplotlib.figure.Figure:
    """
    Plot in-degree and out-degree distributions of the binarized GRN.

    Args:
        adj:            (N, N) adjacency matrix.
        gene_names:     Gene symbols (for top hub gene annotation).
        threshold:      Binarization threshold.
        output_path:    File path to save.
        figsize:        Figure size in inches.

    Returns:
        matplotlib Figure object.
    """
    binary = (adj >= threshold).astype(int)
    np.fill_diagonal(binary, 0)

    out_deg = binary.sum(axis=1)
    in_deg = binary.sum(axis=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    ax1.hist(out_deg, bins=20, color="#E06C75", edgecolor="white", alpha=0.85)
    ax1.set_xlabel("Out-degree (# targets per TF)", fontsize=10)
    ax1.set_ylabel("Count", fontsize=10)
    ax1.set_title("Out-degree distribution", fontsize=11, fontweight="bold")

    ax2.hist(in_deg, bins=20, color="#61AFEF", edgecolor="white", alpha=0.85)
    ax2.set_xlabel("In-degree (# regulators per gene)", fontsize=10)
    ax2.set_ylabel("Count", fontsize=10)
    ax2.set_title("In-degree distribution", fontsize=11, fontweight="bold")

    # Annotate top 5 hub TFs by out-degree
    if gene_names is not None:
        top5 = np.argsort(out_deg)[-5:][::-1]
        hub_text = "Top hub TFs: " + ", ".join(
            f"{gene_names[i]} ({out_deg[i]})" for i in top5
        )
        fig.text(0.5, -0.04, hub_text, ha="center", fontsize=9, style="italic")

    plt.tight_layout()

    if output_path:
        fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
        logger.info(f"Degree distribution saved to {output_path}.")

    return fig


def plot_auroc_auprc_curves(
    pred_scores: np.ndarray,
    true_labels: np.ndarray,
    model_name: str = "CausalDiffGRN",
    output_path: Optional[str | Path] = None,
    figsize: tuple[int, int] = (10, 4),
) -> matplotlib.figure.Figure:
    """
    Plot ROC and Precision-Recall curves side by side.

    Args:
        pred_scores:    (E,) predicted edge scores.
        true_labels:    (E,) binary ground-truth labels.
        model_name:     Label for the model in the legend.
        output_path:    File path to save.
        figsize:        Figure size in inches.

    Returns:
        matplotlib Figure object.
    """
    from sklearn.metrics import (
        roc_curve, auc, precision_recall_curve, average_precision_score
    )

    fpr, tpr, _ = roc_curve(true_labels, pred_scores)
    roc_auc = auc(fpr, tpr)

    precision, recall, _ = precision_recall_curve(true_labels, pred_scores)
    ap = average_precision_score(true_labels, pred_scores)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # ROC curve
    ax1.plot(fpr, tpr, color="#E06C75", lw=2,
             label=f"{model_name} (AUROC = {roc_auc:.3f})")
    ax1.plot([0, 1], [0, 1], "--", color="#ABB2BF", lw=1, label="Random")
    ax1.set_xlabel("False Positive Rate", fontsize=10)
    ax1.set_ylabel("True Positive Rate", fontsize=10)
    ax1.set_title("ROC Curve", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)

    # PR curve
    baseline = true_labels.mean()
    ax2.plot(recall, precision, color="#61AFEF", lw=2,
             label=f"{model_name} (AUPRC = {ap:.3f})")
    ax2.axhline(y=baseline, color="#ABB2BF", linestyle="--", lw=1,
                label=f"Random (baseline = {baseline:.3f})")
    ax2.set_xlabel("Recall", fontsize=10)
    ax2.set_ylabel("Precision", fontsize=10)
    ax2.set_title("Precision-Recall Curve", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)

    plt.tight_layout()

    if output_path:
        fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
        logger.info(f"AUROC/AUPRC curves saved to {output_path}.")

    return fig


def export_edge_list(
    adj: np.ndarray,
    gene_names: list[str],
    threshold: float = 0.5,
    output_path: str | Path = "grn_edges.csv",
    tf_mask: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    Export predicted GRN as a ranked edge list CSV.

    Columns: rank, source_gene, target_gene, weight, is_tf_source
    """
    N = len(gene_names)
    rows = []
    for i in range(N):
        for j in range(N):
            if i != j and adj[i, j] >= threshold:
                rows.append({
                    "source_gene": gene_names[i],
                    "target_gene": gene_names[j],
                    "weight": float(adj[i, j]),
                    "is_tf_source": bool(tf_mask[i]) if tf_mask is not None else None,
                })

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values("weight", ascending=False).reset_index(drop=True)
        df.insert(0, "rank", df.index + 1)

    df.to_csv(str(output_path), index=False)
    logger.info(f"Edge list exported: {len(df)} edges → {output_path}")
    return df
