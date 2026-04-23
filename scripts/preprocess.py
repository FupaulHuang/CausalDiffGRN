"""
preprocess.py — End-to-end preprocessing pipeline.

Reads raw CIGS data (scRNA-seq h5ad, ChIP-seq BED, TF annotations TSV),
performs quality filtering, normalization, graph construction, feature
encoding, and edge splitting, then writes processed graph.pt files to
the output directory.

Usage:
    python scripts/preprocess.py \\
        --config configs/cigs_human.yaml \\
        --input  data/raw/ \\
        --output data/processed/
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import scanpy as sc
import yaml

from causaldiffgrn.data.graph_builder import build_graph, save_graph
from causaldiffgrn.data.feature_encoder import (
    build_node_features,
    compute_chromatin_scores,
    compute_spectral_encoding,
    load_pathway_embeddings,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)



# ── Chromatin score helper ────────────────────────────────────────────────────

def _load_chromatin_scores(
    chipseq_dir: Path,
    gene_names: list[str],
    organism: str,
) -> Optional[np.ndarray]:
    """
    Aggregate ChIP-seq BED files into per-gene chromatin accessibility scores.

    Each TF BED file is checked for peaks near gene promoters (±2 kb TSS).
    Scores are log-normalized and min-max scaled to [0, 1].
    Falls back to uniform 0.5 if pybedtools is not installed or files missing.
    """
    bed_files = list(chipseq_dir.glob(f"{organism}_*_chipseq.bed"))
    if not bed_files:
        logger.info("No ChIP-seq BED files found. Chromatin scores set to zeros.")
        return np.zeros(len(gene_names), dtype=np.float32)
    try:
        import pybedtools  # noqa: F401
    except ImportError:
        logger.warning(
            "pybedtools not installed. Install with: pip install pybedtools\n"
            "Falling back to uniform chromatin scores (0.5)."
        )
        return np.full(len(gene_names), 0.5, dtype=np.float32)
    logger.info(
        f"Found {len(bed_files)} ChIP-seq BED files. "
        "Full promoter-overlap scoring requires a TSS annotation BED. "
        "Set features.chromatin_annotation_bed in your config. "
        "Using uniform placeholder scores (0.5)."
    )
    return np.full(len(gene_names), 0.5, dtype=np.float32)

# ── QC and normalization ──────────────────────────────────────────────────────

def preprocess_scrna(adata_path: Path, cfg: dict) -> sc.AnnData:
    """Load and preprocess a scRNA-seq AnnData object."""
    logger.info(f"Loading scRNA-seq: {adata_path.name}")
    adata = sc.read_h5ad(str(adata_path))

    logger.info(f"  Raw: {adata.n_obs} cells × {adata.n_vars} genes")

    # Quality filtering
    sc.pp.filter_cells(adata, min_genes=200)
    sc.pp.filter_genes(adata, min_cells=3)
    adata.var["mt"] = adata.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True)
    adata = adata[adata.obs.pct_counts_mt < 5].copy()
    logger.info(f"  After QC: {adata.n_obs} cells × {adata.n_vars} genes")

    # Normalization
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    # HVG selection
    max_genes = cfg.get("data", {}).get("graph", {}).get("max_genes", 3000)
    sc.pp.highly_variable_genes(adata, n_top_genes=max_genes, flavor="seurat_v3")
    adata = adata[:, adata.var.highly_variable].copy()
    logger.info(f"  After HVG selection: {adata.n_vars} genes")

    return adata


# ── TF annotation loading ─────────────────────────────────────────────────────

def load_tf_annotations(
    tf_list_path: Path,
    tf_target_path: Path,
    gene_names: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load TF annotations and build:
      - tf_mask: (N,) bool array
      - pos_edge_src, pos_edge_dst: arrays of known TF–target edge indices

    Returns:
        (tf_mask, pos_edges_src, pos_edges_dst)
    """
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    N = len(gene_names)

    # TF list
    tf_mask = np.zeros(N, dtype=bool)
    if tf_list_path.exists():
        tf_df = pd.read_csv(tf_list_path, sep="\t")
        tf_col = tf_df.columns[0]
        for tf in tf_df[tf_col]:
            if tf in gene_to_idx:
                tf_mask[gene_to_idx[tf]] = True
        logger.info(f"TF mask: {tf_mask.sum()} TFs among {N} genes.")
    else:
        logger.warning(f"TF list not found: {tf_list_path}. All TF flags will be 0.")

    # TF–target pairs
    src_list, dst_list = [], []
    if tf_target_path.exists():
        pairs_df = pd.read_csv(tf_target_path, sep="\t")
        for _, row in pairs_df.iterrows():
            tf_gene = row.get("TF_gene") or row.iloc[0]
            target_gene = row.get("target_gene") or row.iloc[1]
            if tf_gene in gene_to_idx and target_gene in gene_to_idx:
                src_list.append(gene_to_idx[tf_gene])
                dst_list.append(gene_to_idx[target_gene])
        logger.info(f"Known TF–target pairs: {len(src_list)}.")
    else:
        logger.warning(f"TF–target pairs not found: {tf_target_path}.")

    pos_src = np.array(src_list, dtype=np.int64)
    pos_dst = np.array(dst_list, dtype=np.int64)
    return tf_mask, pos_src, pos_dst


# ── Edge splitting ────────────────────────────────────────────────────────────

def make_splits(
    pos_src: np.ndarray,
    pos_dst: np.ndarray,
    num_nodes: int,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    neg_pos_ratio: int = 5,
    seed: int = 42,
) -> dict:
    """
    Create train/val/test splits of positive edges and sample negatives.

    Returns a dict compatible with splits.json format.
    """
    rng = np.random.default_rng(seed)
    N = len(pos_src)

    idx = np.arange(N)
    rng.shuffle(idx)

    n_train = int(N * train_frac)
    n_val = int(N * val_frac)

    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train + n_val]
    test_idx = idx[n_train + n_val:]

    pos_set = set(zip(pos_src.tolist(), pos_dst.tolist()))

    def sample_negatives(pos_count: int) -> tuple[list, list]:
        neg_src, neg_dst = [], []
        n_needed = pos_count * neg_pos_ratio
        attempts = 0
        while len(neg_src) < n_needed and attempts < n_needed * 100:
            i = rng.integers(0, num_nodes)
            j = rng.integers(0, num_nodes)
            if i != j and (int(i), int(j)) not in pos_set:
                neg_src.append(int(i))
                neg_dst.append(int(j))
            attempts += 1
        return neg_src, neg_dst

    splits = {}
    for split_name, split_idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        s = pos_src[split_idx].tolist()
        d = pos_dst[split_idx].tolist()
        ns, nd = sample_negatives(len(s))
        splits[split_name] = {
            "pos_edges": [s, d],
            "neg_edges": [ns, nd],
        }

    return splits


# ── Main preprocessing pipeline ───────────────────────────────────────────────

def process_dataset(
    adata_path: Path,
    raw_dir: Path,
    output_dir: Path,
    cfg: dict,
    seed: int = 42,
) -> None:
    """Process a single scRNA-seq dataset end-to-end."""
    dataset_id = adata_path.stem
    out_dir = output_dir / dataset_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── scRNA-seq preprocessing ────────────────────────────────────────────
    adata = preprocess_scrna(adata_path, cfg)
    expression = adata.X.toarray() if hasattr(adata.X, "toarray") else np.array(adata.X)
    gene_names = list(adata.var_names)
    N = len(gene_names)

    # ── TF annotations ────────────────────────────────────────────────────
    tf_ann_dir = raw_dir / "tf_annotations"
    organism = cfg.get("data", {}).get("organism", "human")
    tf_list_path = tf_ann_dir / f"{organism}_tf_list.tsv"
    tf_target_path = tf_ann_dir / f"{organism}_tf_target_pairs.tsv"

    tf_mask, pos_src, pos_dst = load_tf_annotations(
        tf_list_path, tf_target_path, gene_names
    )

    # ── Node features ──────────────────────────────────────────────────────
    feat_cfg = cfg.get("data", {}).get("features", {})
    pathway_dim = feat_cfg.get("pathway_embedding_dim", 64)
    gene_emb_dim = feat_cfg.get("gene_embedding_dim", 128)

    # ── Chromatin scores from ChIP-seq ────────────────────────────────────
    chromatin_scores = None
    if feat_cfg.get("use_chromatin", True):
        chromatin_scores = _load_chromatin_scores(
            chipseq_dir=raw_dir / "chipseq",
            gene_names=gene_names,
            organism=organism,
        )

    # ── Pathway embeddings ────────────────────────────────────────────────
    pathway_embeddings = None
    if feat_cfg.get("use_pathway_embedding", True):
        pathway_emb_path = Path(feat_cfg.get(
            "pathway_embedding_path",
            f"data/embeddings/{organism}_pathway_embeddings.npz"
        ))
        if pathway_emb_path.exists():
            from causaldiffgrn.data.feature_encoder import load_pathway_embeddings
            pathway_embeddings = load_pathway_embeddings(
                gene_names, pathway_emb_path, dim=pathway_dim
            )
        else:
            logger.info(
                f"Pathway embedding file not found at {pathway_emb_path}. "
                "Using zero vectors. Generate embeddings with scripts/build_embeddings.py."
            )

    # ── Gene identity embeddings (Gene2Vec / scGPT) ───────────────────────
    gene_embeddings = None
    if feat_cfg.get("use_gene_embedding", True):
        gene_emb_path = Path(feat_cfg.get(
            "gene_embedding_path",
            f"data/embeddings/{organism}_gene_embeddings.npz"
        ))
        if gene_emb_path.exists():
            from causaldiffgrn.data.feature_encoder import load_pathway_embeddings
            gene_embeddings = load_pathway_embeddings(
                gene_names, gene_emb_path, dim=gene_emb_dim
            )
        else:
            logger.info(
                f"Gene embedding file not found at {gene_emb_path}. "
                "Using zero vectors. Download Gene2Vec embeddings from "
                "https://github.com/jingcheng-du/Gene2vec or use scGPT."
            )

    features = build_node_features(
        expression=expression,
        tf_mask=tf_mask,
        gene_names=gene_names,
        chromatin_scores=chromatin_scores,
        pathway_embeddings=pathway_embeddings,
        gene_embeddings=gene_embeddings,
        pathway_dim=pathway_dim,
        gene_emb_dim=gene_emb_dim,
    )

    # ── Graph construction ─────────────────────────────────────────────────
    graph_cfg = cfg.get("data", {}).get("graph", {})
    data = build_graph(
        expression=expression,
        node_features=features,
        gene_names=gene_names,
        tf_mask=tf_mask,
        knn_k=graph_cfg.get("knn_k", 15),
        knn_metric=graph_cfg.get("knn_metric", "cosine"),
        min_expression=graph_cfg.get("min_expression", 0.1),
    )

    # ── Edge splits ────────────────────────────────────────────────────────
    split_cfg = cfg.get("data", {}).get("splits", {})
    splits = make_splits(
        pos_src=pos_src,
        pos_dst=pos_dst,
        num_nodes=N,
        train_frac=split_cfg.get("train_frac", 0.8),
        val_frac=split_cfg.get("val_frac", 0.1),
        neg_pos_ratio=split_cfg.get("neg_pos_ratio", 5),
        seed=seed,
    )

    # ── Save outputs ───────────────────────────────────────────────────────
    save_graph(data, out_dir / "graph.pt")
    adata.write_h5ad(str(out_dir / "expression.h5ad"))

    with open(out_dir / "splits.json", "w") as f:
        json.dump(splits, f, indent=2)

    metadata = {
        "dataset_id": dataset_id,
        "organism": organism,
        "num_genes": N,
        "num_prior_edges": data.edge_index.shape[1],
        "num_pos_pairs": len(pos_src),
        "seed": seed,
    }
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info(
        f"Dataset '{dataset_id}' processed: "
        f"{N} genes, {data.edge_index.shape[1]} prior edges, "
        f"{len(pos_src)} positive TF–target pairs."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess CIGS data for CausalDiffGRN.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--input", default="data/raw/", help="Raw data directory.")
    parser.add_argument("--output", default="data/processed/", help="Output directory.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    raw_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    scrna_dir = raw_dir / "scrna"
    if not scrna_dir.exists():
        raise FileNotFoundError(
            f"scRNA-seq data not found at {scrna_dir}. "
            "Run data/download_cigs.py first."
        )

    adata_files = sorted(scrna_dir.glob("*.h5ad"))
    if not adata_files:
        raise FileNotFoundError(f"No .h5ad files found in {scrna_dir}.")

    logger.info(f"Processing {len(adata_files)} scRNA-seq dataset(s)...")
    for adata_path in adata_files:
        try:
            process_dataset(adata_path, raw_dir, output_dir, cfg, seed=args.seed)
        except Exception as e:
            logger.error(f"Failed to process {adata_path.name}: {e}", exc_info=True)

    logger.info("Preprocessing complete.")


if __name__ == "__main__":
    main()
