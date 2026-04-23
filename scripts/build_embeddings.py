"""
build_embeddings.py

Pre-compute gene identity and pathway co-membership embeddings
that are used as node features in CausalDiffGRN.

Two embedding types:

1. Gene2Vec embeddings (gene identity)
   - 200-dimensional embeddings trained on gene co-occurrence in PubMed
   - Download from: https://github.com/jingcheng-du/Gene2vec
   - Input:  gene2vec_dim_200_iter_9.bin (word2vec binary)
   - Output: data/embeddings/human_gene_embeddings.npz

2. Pathway co-membership embeddings (biological context)
   - Derived from MSigDB/Reactome pathway gene sets
   - Genes are embedded based on co-occurrence in pathway gene sets
     via PCA of the binary gene × pathway membership matrix
   - Output: data/embeddings/human_pathway_embeddings.npz

Usage:
    # Build Gene2Vec embeddings (requires Gene2Vec binary)
    python scripts/build_embeddings.py gene2vec \\
        --gene2vec_bin data/raw/gene2vec_dim_200_iter_9.bin \\
        --gene_names   data/processed/my_dataset/gene_names.txt \\
        --output       data/embeddings/human_gene_embeddings.npz

    # Build pathway embeddings (auto-downloads MSigDB via gseapy)
    python scripts/build_embeddings.py pathway \\
        --organism human \\
        --gene_names data/processed/my_dataset/gene_names.txt \\
        --output     data/embeddings/human_pathway_embeddings.npz \\
        --dim        64
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


# ── Gene2Vec ──────────────────────────────────────────────────────────────────

def build_gene2vec_embeddings(
    gene2vec_bin: Path,
    gene_names: list[str],
    output_path: Path,
    dim: int = 200,
) -> np.ndarray:
    """
    Load pre-trained Gene2Vec embeddings and align to a target gene list.

    Args:
        gene2vec_bin:  Path to Gene2Vec binary file (.bin, word2vec format).
        gene_names:    List of gene symbols to embed.
        output_path:   Where to save the .npz file.
        dim:           Embedding dimension (200 for standard Gene2Vec).

    Returns:
        (N, dim) float32 embedding matrix, zeros for unknown genes.
    """
    try:
        from gensim.models import KeyedVectors
    except ImportError:
        raise ImportError("gensim required: pip install gensim")

    logger.info(f"Loading Gene2Vec from {gene2vec_bin}...")
    wv = KeyedVectors.load_word2vec_format(str(gene2vec_bin), binary=True)
    vocab = set(wv.key_to_index.keys())

    N = len(gene_names)
    embeddings = np.zeros((N, dim), dtype=np.float32)

    found = 0
    for i, gene in enumerate(gene_names):
        # Try exact match, then uppercase, then title case
        for variant in [gene, gene.upper(), gene.capitalize()]:
            if variant in vocab:
                embeddings[i] = wv[variant]
                found += 1
                break

    coverage = found / N * 100
    logger.info(f"Gene2Vec coverage: {found}/{N} ({coverage:.1f}%)")
    if coverage < 50:
        logger.warning(
            "Low Gene2Vec coverage. Consider using scGPT embeddings instead, "
            "which have better single-cell gene coverage."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(output_path),
        gene_names=np.array(gene_names),
        embeddings=embeddings,
    )
    logger.info(f"Gene embeddings saved to {output_path}. Shape: {embeddings.shape}")
    return embeddings


# ── Pathway co-membership embeddings ─────────────────────────────────────────

def build_pathway_embeddings(
    gene_names: list[str],
    output_path: Path,
    organism: str = "human",
    gene_set_sources: list[str] | None = None,
    dim: int = 64,
    min_pathway_size: int = 10,
    max_pathway_size: int = 500,
) -> np.ndarray:
    """
    Build pathway co-membership embeddings via PCA of the gene × pathway matrix.

    Gene sets are downloaded from MSigDB using the gseapy library.

    Args:
        gene_names:         List of N gene symbols.
        output_path:        Where to save the .npz file.
        organism:           'human' or 'mouse'.
        gene_set_sources:   MSigDB gene set collections to use.
                            Defaults to ['KEGG_2021_Human', 'Reactome_2022',
                            'GO_Biological_Process_2021'].
        dim:                PCA output dimensionality (embedding size).
        min_pathway_size:   Minimum pathway size to include.
        max_pathway_size:   Maximum pathway size to include.

    Returns:
        (N, dim) float32 embedding matrix.
    """
    try:
        import gseapy as gp
        from sklearn.decomposition import TruncatedSVD
        from sklearn.preprocessing import normalize as skl_normalize
    except ImportError:
        raise ImportError(
            "Required packages: pip install gseapy scikit-learn"
        )

    if gene_set_sources is None:
        if organism == "human":
            gene_set_sources = [
                "KEGG_2021_Human",
                "Reactome_2022",
                "GO_Biological_Process_2021",
            ]
        else:
            gene_set_sources = [
                "KEGG_2019_Mouse",
                "Reactome_2022",
                "GO_Biological_Process_2021",
            ]

    N = len(gene_names)
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}

    # Collect all pathways from all sources
    all_pathways: dict[str, set[str]] = {}
    for source in gene_set_sources:
        logger.info(f"Downloading gene sets: {source}...")
        try:
            gs_dict = gp.get_library(name=source, organism=organism.capitalize())
            for pw_name, gene_list in gs_dict.items():
                filtered = {
                    g for g in gene_list
                    if g in gene_to_idx
                }
                if min_pathway_size <= len(filtered) <= max_pathway_size:
                    all_pathways[f"{source}/{pw_name}"] = filtered
        except Exception as e:
            logger.warning(f"Failed to download {source}: {e}")

    n_pathways = len(all_pathways)
    logger.info(
        f"Building gene × pathway matrix: {N} genes × {n_pathways} pathways..."
    )

    if n_pathways == 0:
        logger.error("No pathways downloaded. Returning zero embeddings.")
        embeddings = np.zeros((N, dim), dtype=np.float32)
    else:
        # Binary gene × pathway membership matrix (sparse CSR)
        import scipy.sparse as sp
        rows, cols = [], []
        for j, (_, gene_set) in enumerate(all_pathways.items()):
            for gene in gene_set:
                rows.append(gene_to_idx[gene])
                cols.append(j)

        gp_matrix = sp.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(N, n_pathways),
        )

        # TF-IDF weighting: down-weight ubiquitous genes
        # (genes in many pathways) analogous to IDF in NLP
        idf = np.log(n_pathways / (1 + np.asarray(gp_matrix.sum(axis=0)).flatten()))
        gp_matrix_weighted = gp_matrix.multiply(idf)

        # Row-normalize
        gp_matrix_norm = skl_normalize(gp_matrix_weighted, norm="l2")

        # PCA via TruncatedSVD (handles sparse input)
        actual_dim = min(dim, n_pathways - 1, N - 1)
        svd = TruncatedSVD(n_components=actual_dim, random_state=42)
        embeddings_svd = svd.fit_transform(gp_matrix_norm).astype(np.float32)

        # Pad to full dim if needed
        embeddings = np.zeros((N, dim), dtype=np.float32)
        embeddings[:, :actual_dim] = embeddings_svd

        var_explained = svd.explained_variance_ratio_.sum()
        logger.info(
            f"PCA complete: {actual_dim} components explain "
            f"{var_explained * 100:.1f}% of pathway variance."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(output_path),
        gene_names=np.array(gene_names),
        embeddings=embeddings,
    )
    logger.info(f"Pathway embeddings saved to {output_path}. Shape: {embeddings.shape}")
    return embeddings


# ── Main ──────────────────────────────────────────────────────────────────────

def load_gene_names(gene_names_path: Path) -> list[str]:
    """Load gene names from a text file (one per line)."""
    with open(gene_names_path) as f:
        return [line.strip() for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build gene and pathway embeddings for CausalDiffGRN.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ── gene2vec subcommand ───────────────────────────────────────────────
    p_g2v = subparsers.add_parser("gene2vec", help="Build Gene2Vec embeddings.")
    p_g2v.add_argument(
        "--gene2vec_bin", required=True,
        help="Path to Gene2Vec .bin file. "
             "Download from https://github.com/jingcheng-du/Gene2vec"
    )
    p_g2v.add_argument(
        "--gene_names", required=True,
        help="Path to gene_names.txt (one gene per line)."
    )
    p_g2v.add_argument(
        "--output", default="data/embeddings/human_gene_embeddings.npz"
    )
    p_g2v.add_argument("--dim", type=int, default=200)

    # ── pathway subcommand ────────────────────────────────────────────────
    p_pw = subparsers.add_parser("pathway", help="Build pathway co-membership embeddings.")
    p_pw.add_argument(
        "--gene_names", required=True,
        help="Path to gene_names.txt (one gene per line)."
    )
    p_pw.add_argument("--organism", default="human", choices=["human", "mouse"])
    p_pw.add_argument(
        "--output", default="data/embeddings/human_pathway_embeddings.npz"
    )
    p_pw.add_argument("--dim", type=int, default=64)
    p_pw.add_argument(
        "--gene_sets",
        default="KEGG_2021_Human,Reactome_2022,GO_Biological_Process_2021",
        help="Comma-separated MSigDB gene set collections."
    )
    p_pw.add_argument("--min_pathway_size", type=int, default=10)
    p_pw.add_argument("--max_pathway_size", type=int, default=500)

    args = parser.parse_args()

    gene_names = load_gene_names(Path(args.gene_names))
    logger.info(f"Loaded {len(gene_names)} gene names from {args.gene_names}.")

    if args.command == "gene2vec":
        build_gene2vec_embeddings(
            gene2vec_bin=Path(args.gene2vec_bin),
            gene_names=gene_names,
            output_path=Path(args.output),
            dim=args.dim,
        )

    elif args.command == "pathway":
        gene_sets = [s.strip() for s in args.gene_sets.split(",")]
        build_pathway_embeddings(
            gene_names=gene_names,
            output_path=Path(args.output),
            organism=args.organism,
            gene_set_sources=gene_sets,
            dim=args.dim,
            min_pathway_size=args.min_pathway_size,
            max_pathway_size=args.max_pathway_size,
        )


if __name__ == "__main__":
    main()
