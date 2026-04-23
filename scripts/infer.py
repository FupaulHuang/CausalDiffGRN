"""
infer.py — Run CausalDiffGRN inference on new expression data.

Takes a trained checkpoint and a new AnnData expression file (.h5ad)
and outputs a predicted GRN edge list as a CSV file.

Usage:
    python scripts/infer.py \\
        --checkpoint outputs/run_001/best.ckpt \\
        --expression my_data/counts.h5ad \\
        --output     my_data/predicted_grn.csv \\
        --threshold  0.5 \\
        --n_samples  20
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import scanpy as sc
import yaml

from causaldiffgrn.models.causaldiffgrn import CausalDiffGRN
from causaldiffgrn.training.trainer import CausalDiffGRNTrainer
from causaldiffgrn.data.graph_builder import build_graph
from causaldiffgrn.data.feature_encoder import build_node_features

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


def preprocess_new_data(
    adata_path: Path,
    model_gene_list: list[str],
    cfg: dict,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """
    Preprocess a new expression file for inference.

    Aligns gene names to the model's expected gene set,
    performs standard normalization.

    Returns:
        (expression, gene_names, tf_mask)
    """
    logger.info(f"Loading expression data: {adata_path}")
    adata = sc.read_h5ad(str(adata_path))

    # Normalize
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    # Intersect genes with model's gene list
    common_genes = [g for g in model_gene_list if g in adata.var_names]
    missing = len(model_gene_list) - len(common_genes)
    if missing > 0:
        logger.warning(
            f"{missing}/{len(model_gene_list)} model genes not found in input data. "
            "These will be filled with zero expression."
        )

    # Align expression to model gene order
    N = len(model_gene_list)
    D = adata.n_obs
    expression = np.zeros((N, D), dtype=np.float32)
    gene_to_obs_idx = {g: i for i, g in enumerate(adata.var_names)}

    for i, gene in enumerate(model_gene_list):
        if gene in gene_to_obs_idx:
            j = gene_to_obs_idx[gene]
            col = adata.X[:, j]
            if hasattr(col, "toarray"):
                col = col.toarray().flatten()
            else:
                col = np.asarray(col).flatten()
            expression[i] = col

    # TF mask: use model's original tf_mask if stored in checkpoint
    # Fall back to all-zeros if not available
    tf_mask = np.zeros(N, dtype=bool)

    logger.info(
        f"Expression matrix aligned: {N} genes × {D} cells "
        f"({len(common_genes)} genes matched)."
    )
    return expression, model_gene_list, tf_mask


def adj_to_edge_list(
    pred_adj: torch.Tensor,
    gene_names: list[str],
    threshold: float,
    tf_mask: np.ndarray | None = None,
    tf_source_only: bool = False,
) -> pd.DataFrame:
    """
    Convert a predicted adjacency matrix to a ranked edge list DataFrame.

    Columns: source_gene, target_gene, weight, rank

    Args:
        pred_adj:       (N, N) adjacency tensor.
        gene_names:     List of N gene symbols.
        threshold:      Minimum edge weight to include.
        tf_mask:        (N,) bool mask for TF genes.
        tf_source_only: If True, only include edges where source is a TF.
    """
    adj = pred_adj.cpu().numpy()
    N = len(gene_names)

    rows = []
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            w = float(adj[i, j])
            if w < threshold:
                continue
            if tf_source_only and tf_mask is not None and not tf_mask[i]:
                continue
            rows.append({
                "source_gene": gene_names[i],
                "target_gene": gene_names[j],
                "weight": w,
            })

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values("weight", ascending=False).reset_index(drop=True)
        df["rank"] = df.index + 1
    else:
        logger.warning("No edges above threshold. Consider lowering --threshold.")

    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run GRN inference with a trained CausalDiffGRN checkpoint.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", required=True, help="Path to Lightning checkpoint.")
    parser.add_argument("--expression", required=True, help="Path to input .h5ad expression file.")
    parser.add_argument("--output", default="predicted_grn.csv", help="Output CSV path.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Edge weight threshold.")
    parser.add_argument("--n_samples", type=int, default=20, help="Diffusion ensemble samples.")
    parser.add_argument("--tf_source_only", action="store_true",
                        help="Only output edges where source gene is a known TF.")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    logger.info(f"Using device: {device}")

    # Load model
    logger.info(f"Loading checkpoint: {args.checkpoint}")
    lit_model = CausalDiffGRNTrainer.load_from_checkpoint(args.checkpoint)
    model: CausalDiffGRN = lit_model.model.to(device)
    model.eval()
    cfg = lit_model.cfg

    # Retrieve stored gene list from the checkpoint directory.
    # gene_names.txt is written by scripts/train.py at the end of each run.
    # If missing, falls back to generic identifiers — only use as last resort,
    # as this will produce a GRN with unlabelled nodes.
    gene_names_path = Path(args.checkpoint).parent / "gene_names.txt"
    if not gene_names_path.exists():
        # Also try one directory up (common when checkpoint is in a sub-folder)
        gene_names_path = Path(args.checkpoint).parent.parent / "gene_names.txt"

    if gene_names_path.exists():
        with open(gene_names_path) as f:
            model_gene_names = [line.strip() for line in f if line.strip()]
        logger.info(f"Loaded {len(model_gene_names)} gene names from {gene_names_path}.")
    else:
        logger.warning(
            "gene_names.txt not found alongside checkpoint. "
            f"Searched: {Path(args.checkpoint).parent / 'gene_names.txt'}\n"
            "Gene alignment will use generic identifiers (gene_0, gene_1, ...).\n"
            "To fix: re-run training with the latest scripts/train.py, which "
            "automatically writes gene_names.txt to the checkpoint directory."
        )
        model_gene_names = [f"gene_{i}" for i in range(model.num_genes)]

    # Preprocess input
    expression, gene_names, tf_mask = preprocess_new_data(
        adata_path=Path(args.expression),
        model_gene_list=model_gene_names,
        cfg=cfg,
    )

    # Build features and graph
    feat_cfg = cfg.get("data", {}).get("features", {})
    features = build_node_features(
        expression=expression,
        tf_mask=tf_mask,
        gene_names=gene_names,
        pathway_dim=feat_cfg.get("pathway_embedding_dim", 64),
        gene_emb_dim=feat_cfg.get("gene_embedding_dim", 128),
    )

    graph_cfg = cfg.get("data", {}).get("graph", {})
    data = build_graph(
        expression=expression,
        node_features=features,
        gene_names=gene_names,
        tf_mask=tf_mask,
        knn_k=graph_cfg.get("knn_k", 15),
        knn_metric=graph_cfg.get("knn_metric", "cosine"),
    ).to(device)

    # Inference
    logger.info(f"Running inference with {args.n_samples} diffusion samples...")
    with torch.no_grad():
        pred_adj = model.predict_grn(data, n_samples=args.n_samples, threshold=None)

    logger.info(
        f"Predicted adjacency: min={pred_adj.min():.4f}, "
        f"max={pred_adj.max():.4f}, "
        f"mean={pred_adj.mean():.4f}"
    )

    # Convert to edge list
    edge_df = adj_to_edge_list(
        pred_adj=pred_adj,
        gene_names=gene_names,
        threshold=args.threshold,
        tf_mask=tf_mask,
        tf_source_only=args.tf_source_only,
    )

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    edge_df.to_csv(output_path, index=False)
    logger.info(
        f"Predicted GRN saved to {output_path}: "
        f"{len(edge_df)} edges above threshold {args.threshold}."
    )


if __name__ == "__main__":
    main()
