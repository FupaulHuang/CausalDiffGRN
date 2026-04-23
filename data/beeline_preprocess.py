"""
beeline_preprocess.py

Download and preprocess BEELINE benchmark datasets for CausalDiffGRN evaluation.

BEELINE (https://github.com/Murali-group/Beeline) provides curated synthetic
and real single-cell expression datasets with known GRN ground truths —
the standard evaluation suite for GRN inference methods.

This script:
  1. Downloads BEELINE input data (expression + ground truth GRNs)
  2. Normalizes expression matrices
  3. Builds co-expression graphs consistent with the CIGS preprocessing pipeline
  4. Saves processed graph.pt + splits.json in data/beeline/<dataset_name>/

Usage:
    python data/beeline_preprocess.py --output_dir data/beeline/

Datasets included:
  - mESC     Mouse embryonic stem cells (real)
  - hESC     Human embryonic stem cells (real)
  - mCAD     Mouse cardiac development (real)
  - mDC      Mouse dendritic cell activation (real)
  - BoolODE  Synthetic Boolean ODE networks (x3 sizes)
"""

from __future__ import annotations

import argparse
import json
import logging
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests
import torch
from tqdm import tqdm

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)

# BEELINE dataset registry
# Each entry: display_name → dict with expression and ground truth URLs
# Source: https://github.com/Murali-group/Beeline/tree/master/BEELINE-data
BEELINE_DATASETS = {
    "mESC": {
        "description": "Mouse embryonic stem cells",
        "expr_url": (
            "https://raw.githubusercontent.com/Murali-group/Beeline/"
            "master/BEELINE-data/inputs/Curated/mESC/ExpressionData.csv"
        ),
        "gt_url": (
            "https://raw.githubusercontent.com/Murali-group/Beeline/"
            "master/BEELINE-data/inputs/Curated/mESC/refNetwork.csv"
        ),
    },
    "hESC": {
        "description": "Human embryonic stem cells",
        "expr_url": (
            "https://raw.githubusercontent.com/Murali-group/Beeline/"
            "master/BEELINE-data/inputs/Curated/hESC/ExpressionData.csv"
        ),
        "gt_url": (
            "https://raw.githubusercontent.com/Murali-group/Beeline/"
            "master/BEELINE-data/inputs/Curated/hESC/refNetwork.csv"
        ),
    },
    "mCAD": {
        "description": "Mouse cardiac development",
        "expr_url": (
            "https://raw.githubusercontent.com/Murali-group/Beeline/"
            "master/BEELINE-data/inputs/Curated/mCAD/ExpressionData.csv"
        ),
        "gt_url": (
            "https://raw.githubusercontent.com/Murali-group/Beeline/"
            "master/BEELINE-data/inputs/Curated/mCAD/refNetwork.csv"
        ),
    },
    "mDC": {
        "description": "Mouse dendritic cell activation",
        "expr_url": (
            "https://raw.githubusercontent.com/Murali-group/Beeline/"
            "master/BEELINE-data/inputs/Curated/mDC/ExpressionData.csv"
        ),
        "gt_url": (
            "https://raw.githubusercontent.com/Murali-group/Beeline/"
            "master/BEELINE-data/inputs/Curated/mDC/refNetwork.csv"
        ),
    },
}


def download_csv(url: str, desc: str = "") -> Optional[pd.DataFrame]:
    """Download a CSV file from a URL and return as a DataFrame."""
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        from io import StringIO
        return pd.read_csv(StringIO(resp.text), index_col=0)
    except Exception as e:
        logger.error(f"Failed to download {desc} from {url}: {e}")
        return None


def normalize_expression(expr_df: pd.DataFrame) -> np.ndarray:
    """
    Normalize BEELINE expression matrix.

    BEELINE expression matrices are genes × cells (rows = genes, cols = cells).
    Returns (N_genes, N_cells) log1p-normalized float32 array.
    """
    mat = expr_df.values.astype(np.float32)  # (genes, cells)
    # Library-size normalize each cell (column)
    col_sums = mat.sum(axis=0, keepdims=True)
    col_sums = np.where(col_sums == 0, 1, col_sums)
    mat = mat / col_sums * 1e4
    # Log transform
    mat = np.log1p(mat)
    return mat


def parse_ground_truth(
    gt_df: pd.DataFrame,
    gene_names: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Parse BEELINE ground truth refNetwork.csv into edge index arrays.

    BEELINE refNetwork.csv format:
        Gene1,Gene2[,Type]
    where Gene1 regulates Gene2.

    Returns:
        (pos_src, pos_dst) arrays of gene indices.
    """
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}

    src_list, dst_list = [], []
    col_names = gt_df.columns.tolist() if gt_df.columns[0] != "Gene1" else None

    # Handle both with-and-without header formats
    for _, row in gt_df.iterrows():
        g1 = str(row.iloc[0]).strip()
        g2 = str(row.iloc[1]).strip()
        if g1 in gene_to_idx and g2 in gene_to_idx:
            src_list.append(gene_to_idx[g1])
            dst_list.append(gene_to_idx[g2])

    logger.info(
        f"  Ground truth edges: {len(src_list)} "
        f"(of {len(gt_df)} raw pairs; "
        f"{len(gt_df) - len(src_list)} not in expression gene set)"
    )
    return np.array(src_list, dtype=np.int64), np.array(dst_list, dtype=np.int64)


def sample_negatives(
    pos_src: np.ndarray,
    pos_dst: np.ndarray,
    num_nodes: int,
    ratio: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample negative edges at a given ratio to positive edges."""
    rng = np.random.default_rng(seed)
    pos_set = set(zip(pos_src.tolist(), pos_dst.tolist()))
    needed = len(pos_src) * ratio
    neg_src, neg_dst = [], []
    attempts = 0
    while len(neg_src) < needed and attempts < needed * 100:
        i, j = rng.integers(0, num_nodes, size=2)
        if i != j and (int(i), int(j)) not in pos_set:
            neg_src.append(int(i))
            neg_dst.append(int(j))
        attempts += 1
    return np.array(neg_src, dtype=np.int64), np.array(neg_dst, dtype=np.int64)


def process_beeline_dataset(
    name: str,
    meta: dict,
    output_dir: Path,
    knn_k: int = 15,
    neg_pos_ratio: int = 5,
    seed: int = 42,
) -> bool:
    """
    Download, preprocess, and save a single BEELINE dataset.

    Returns True on success, False on failure.
    """
    ds_dir = output_dir / name
    ds_dir.mkdir(parents=True, exist_ok=True)

    # Skip if already processed
    if (ds_dir / "graph.pt").exists() and (ds_dir / "splits.json").exists():
        logger.info(f"  {name}: already processed, skipping.")
        return True

    logger.info(f"Processing {name} — {meta['description']}...")

    # ── Download ──────────────────────────────────────────────────────────
    expr_df = download_csv(meta["expr_url"], f"{name} expression")
    gt_df   = download_csv(meta["gt_url"],   f"{name} ground truth")

    if expr_df is None or gt_df is None:
        logger.error(f"  {name}: download failed. Skipping.")
        return False

    # ── Expression matrix ─────────────────────────────────────────────────
    gene_names  = list(expr_df.index)
    expression  = normalize_expression(expr_df)   # (N, D)
    N = len(gene_names)
    logger.info(f"  Expression: {N} genes × {expression.shape[1]} cells")

    # ── Ground truth ──────────────────────────────────────────────────────
    pos_src, pos_dst = parse_ground_truth(gt_df, gene_names)
    if len(pos_src) == 0:
        logger.warning(f"  {name}: no ground truth edges found after gene filtering.")
        return False

    # ── Negative sampling ─────────────────────────────────────────────────
    neg_src, neg_dst = sample_negatives(pos_src, pos_dst, N, neg_pos_ratio, seed)

    # ── Build graph (using CausalDiffGRN pipeline) ────────────────────────
    try:
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from causaldiffgrn.data.graph_builder import build_graph, save_graph
        from causaldiffgrn.data.feature_encoder import build_node_features

        tf_mask  = np.zeros(N, dtype=bool)   # BEELINE has no TF annotation
        features = build_node_features(expression, tf_mask, gene_names)
        data = build_graph(
            expression=expression,
            node_features=features,
            gene_names=gene_names,
            tf_mask=tf_mask,
            knn_k=knn_k,
        )
        save_graph(data, ds_dir / "graph.pt")
    except Exception as e:
        logger.error(f"  {name}: graph construction failed: {e}", exc_info=True)
        return False

    # ── Save splits (all positive edges go to evaluation — no train split) ─
    splits = {
        "all": {
            "pos_edges": [pos_src.tolist(), pos_dst.tolist()],
            "neg_edges": [neg_src.tolist(), neg_dst.tolist()],
        },
        "test": {
            "pos_edges": [pos_src.tolist(), pos_dst.tolist()],
            "neg_edges": [neg_src.tolist(), neg_dst.tolist()],
        },
    }
    with open(ds_dir / "splits.json", "w") as f:
        json.dump(splits, f, indent=2)

    # ── Metadata ───────────────────────────────────────────────────────────
    meta_out = {
        "dataset": name,
        "description": meta["description"],
        "num_genes": N,
        "num_cells": expression.shape[1],
        "num_pos_edges": len(pos_src),
        "num_neg_edges": len(neg_src),
        "neg_pos_ratio": neg_pos_ratio,
        "knn_k": knn_k,
        "seed": seed,
    }
    with open(ds_dir / "metadata.json", "w") as f:
        json.dump(meta_out, f, indent=2)

    # ── Save gene names ────────────────────────────────────────────────────
    with open(ds_dir / "gene_names.txt", "w") as f:
        f.write("\n".join(gene_names) + "\n")

    logger.info(
        f"  {name}: saved. "
        f"{N} genes | {len(pos_src)} pos edges | {len(neg_src)} neg edges"
    )
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and preprocess BEELINE benchmark datasets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output_dir", default="data/beeline/",
        help="Output directory for processed BEELINE datasets."
    )
    parser.add_argument(
        "--datasets", default="all",
        help=(
            "Comma-separated dataset names to process, or 'all'. "
            f"Available: {', '.join(BEELINE_DATASETS.keys())}"
        ),
    )
    parser.add_argument("--knn_k", type=int, default=15)
    parser.add_argument("--neg_pos_ratio", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.datasets == "all":
        datasets = BEELINE_DATASETS
    else:
        requested = [d.strip() for d in args.datasets.split(",")]
        datasets = {k: v for k, v in BEELINE_DATASETS.items() if k in requested}
        missing = set(requested) - set(datasets.keys())
        if missing:
            logger.warning(f"Unknown datasets: {missing}. Skipping.")

    logger.info(f"Processing {len(datasets)} BEELINE dataset(s)...")

    results = {}
    for name, meta in datasets.items():
        success = process_beeline_dataset(
            name=name,
            meta=meta,
            output_dir=output_dir,
            knn_k=args.knn_k,
            neg_pos_ratio=args.neg_pos_ratio,
            seed=args.seed,
        )
        results[name] = "OK" if success else "FAILED"

    logger.info("\nBEELINE preprocessing summary:")
    for name, status in results.items():
        logger.info(f"  {name}: {status}")

    n_ok = sum(1 for s in results.values() if s == "OK")
    logger.info(f"\n{n_ok}/{len(results)} datasets processed successfully.")
    logger.info(f"Output: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
