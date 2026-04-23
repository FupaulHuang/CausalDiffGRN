"""
test_data.py — Unit tests for data loading, graph construction, and feature encoding.
"""

import numpy as np
import pytest
import torch

from causaldiffgrn.data.graph_builder import build_graph
from causaldiffgrn.data.feature_encoder import (
    build_node_features,
    compute_chromatin_scores,
    compute_spectral_encoding,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def small_expression():
    """(20 genes, 50 cells) synthetic expression matrix."""
    rng = np.random.default_rng(42)
    return rng.exponential(scale=1.5, size=(20, 50)).astype(np.float32)


@pytest.fixture
def gene_names():
    return [f"GENE{i:03d}" for i in range(20)]


@pytest.fixture
def tf_mask():
    mask = np.zeros(20, dtype=bool)
    mask[[0, 3, 7]] = True   # 3 TFs
    return mask


# ── Graph builder tests ───────────────────────────────────────────────────────

class TestBuildGraph:
    def test_basic(self, small_expression, gene_names, tf_mask):
        features = build_node_features(small_expression, tf_mask, gene_names)
        data = build_graph(
            expression=small_expression,
            node_features=features,
            gene_names=gene_names,
            tf_mask=tf_mask,
            knn_k=5,
        )

        assert data.num_nodes == 20
        assert data.x.shape == (20, features.shape[1])
        assert data.edge_index.shape[0] == 2
        assert data.edge_index.shape[1] > 0
        assert data.tf_mask.sum().item() == 3

    def test_no_self_loops(self, small_expression, gene_names, tf_mask):
        features = build_node_features(small_expression, tf_mask, gene_names)
        data = build_graph(
            expression=small_expression,
            node_features=features,
            gene_names=gene_names,
            tf_mask=tf_mask,
            knn_k=5,
            self_loops=False,
        )
        src, dst = data.edge_index
        assert (src == dst).sum().item() == 0, "Self-loops should be removed."

    def test_with_pos_edges(self, small_expression, gene_names, tf_mask):
        pos_src = np.array([0, 3, 7])
        pos_dst = np.array([1, 5, 12])
        features = build_node_features(small_expression, tf_mask, gene_names)
        data = build_graph(
            expression=small_expression,
            node_features=features,
            gene_names=gene_names,
            tf_mask=tf_mask,
            knn_k=5,
            tf_target_pairs=np.stack([pos_src, pos_dst]),
        )
        assert hasattr(data, "pos_edge_index")
        assert data.pos_edge_index.shape == (2, 3)

    def test_knn_k_respected(self, small_expression, gene_names, tf_mask):
        features = build_node_features(small_expression, tf_mask, gene_names)
        data_k5 = build_graph(small_expression, features, gene_names, tf_mask, knn_k=5)
        data_k10 = build_graph(small_expression, features, gene_names, tf_mask, knn_k=10)
        # More neighbors → more edges
        assert data_k10.edge_index.shape[1] >= data_k5.edge_index.shape[1]


# ── Feature encoder tests ─────────────────────────────────────────────────────

class TestBuildNodeFeatures:
    def test_shape(self, small_expression, tf_mask, gene_names):
        features = build_node_features(small_expression, tf_mask, gene_names)
        N = len(gene_names)
        # 1 + 1 + 1 + 1 + 64 + 128 = 196
        assert features.shape == (N, 196)

    def test_dtype(self, small_expression, tf_mask, gene_names):
        features = build_node_features(small_expression, tf_mask, gene_names)
        assert features.dtype == np.float32

    def test_tf_flag_correct(self, small_expression, tf_mask, gene_names):
        features = build_node_features(small_expression, tf_mask, gene_names)
        # TF flag is index 2
        tf_col = features[:, 2]
        assert tf_col[0] == 1.0, "Gene 0 is a TF."
        assert tf_col[1] == 0.0, "Gene 1 is not a TF."

    def test_custom_pathway_dim(self, small_expression, tf_mask, gene_names):
        path_emb = np.random.randn(20, 32).astype(np.float32)
        features = build_node_features(
            small_expression, tf_mask, gene_names,
            pathway_embeddings=path_emb,
            pathway_dim=32,
            gene_emb_dim=64,
        )
        assert features.shape == (20, 1 + 1 + 1 + 1 + 32 + 64)

    def test_missing_optional_features_zero_fill(self, small_expression, tf_mask, gene_names):
        """If optional features are None, they should be zero-filled."""
        features = build_node_features(
            small_expression, tf_mask, gene_names,
            chromatin_scores=None,
            pathway_embeddings=None,
            gene_embeddings=None,
        )
        # Pathway columns (indices 4:68) should all be zero
        assert (features[:, 4:68] == 0).all()

    def test_wrong_shape_raises(self, small_expression, tf_mask, gene_names):
        bad_emb = np.zeros((10, 64), dtype=np.float32)  # wrong N
        with pytest.raises(AssertionError):
            build_node_features(
                small_expression, tf_mask, gene_names,
                pathway_embeddings=bad_emb,
            )


class TestChromatinScores:
    def test_output_range(self):
        import scipy.sparse as sp
        mat = sp.csr_matrix(np.random.randint(0, 2, size=(10, 20)).astype(np.float32))
        scores = compute_chromatin_scores(mat)
        assert scores.shape == (20,)
        assert scores.min() >= 0.0 - 1e-6
        assert scores.max() <= 1.0 + 1e-6


class TestSpectralEncoding:
    def test_shape(self):
        src = np.array([0, 1, 2, 3, 0])
        dst = np.array([1, 2, 3, 0, 2])
        edge_index = np.stack([src, dst])
        enc = compute_spectral_encoding(edge_index, num_nodes=5, k=4)
        assert enc.shape == (5, 4)

    def test_disconnected_graph(self):
        """Should not crash on disconnected graphs."""
        edge_index = np.array([[0, 1], [1, 0]])
        enc = compute_spectral_encoding(edge_index, num_nodes=10, k=4)
        assert enc.shape == (10, 4)
