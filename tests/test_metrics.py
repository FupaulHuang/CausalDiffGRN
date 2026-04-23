"""
test_metrics.py — Unit tests for GRN evaluation metrics.
"""

import numpy as np
import pytest
import torch

from causaldiffgrn.evaluation.metrics import (
    evaluate_grn,
    GRNMetrics,
    _early_precision,
    _causal_accuracy,
    _structural_hamming_distance,
)

N = 10  # small gene count


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def perfect_prediction():
    """Adjacency where predicted = true."""
    true_pos = np.array([[0, 2, 4], [1, 3, 5]])
    true_neg = np.array([[1, 3, 7], [6, 8, 9]])
    adj = np.zeros((N, N), dtype=np.float32)
    adj[true_pos[0], true_pos[1]] = 1.0
    return adj, true_pos, true_neg


@pytest.fixture
def random_prediction():
    rng = np.random.default_rng(123)
    true_pos = np.array([[0, 2, 4, 6], [1, 3, 5, 7]])
    true_neg = np.array([[1, 3, 7, 8], [6, 8, 9, 4]])
    adj = rng.random((N, N)).astype(np.float32)
    np.fill_diagonal(adj, 0)
    return adj, true_pos, true_neg


# ── GRNMetrics tests ──────────────────────────────────────────────────────────

class TestEvaluateGRN:
    def test_perfect_auroc(self, perfect_prediction):
        adj, pos, neg = perfect_prediction
        metrics = evaluate_grn(adj, pos, neg)
        assert metrics.auroc == pytest.approx(1.0, abs=1e-4)

    def test_perfect_auprc(self, perfect_prediction):
        adj, pos, neg = perfect_prediction
        metrics = evaluate_grn(adj, pos, neg)
        assert metrics.auprc == pytest.approx(1.0, abs=1e-4)

    def test_random_auroc_range(self, random_prediction):
        adj, pos, neg = random_prediction
        metrics = evaluate_grn(adj, pos, neg)
        assert 0.0 <= metrics.auroc <= 1.0

    def test_returns_grn_metrics(self, random_prediction):
        adj, pos, neg = random_prediction
        metrics = evaluate_grn(adj, pos, neg)
        assert isinstance(metrics, GRNMetrics)

    def test_torch_tensor_input(self, random_prediction):
        adj, pos, neg = random_prediction
        adj_tensor = torch.tensor(adj)
        metrics = evaluate_grn(adj_tensor, pos, neg)
        assert 0.0 <= metrics.auroc <= 1.0

    def test_fixed_threshold(self, random_prediction):
        adj, pos, neg = random_prediction
        metrics = evaluate_grn(adj, pos, neg, threshold=0.5)
        assert metrics.threshold_used == 0.5

    def test_f1_range(self, random_prediction):
        adj, pos, neg = random_prediction
        metrics = evaluate_grn(adj, pos, neg)
        assert 0.0 <= metrics.f1 <= 1.0

    def test_with_directed_adj(self, perfect_prediction):
        adj, pos, neg = perfect_prediction
        true_dir = np.zeros((N, N))
        true_dir[pos[0], pos[1]] = 1  # correct direction
        metrics = evaluate_grn(adj, pos, neg, true_directed_adj=true_dir)
        assert metrics.causal_accuracy is not None
        assert metrics.shd is not None

    def test_metrics_str(self, random_prediction):
        adj, pos, neg = random_prediction
        metrics = evaluate_grn(adj, pos, neg)
        s = str(metrics)
        assert "AUROC" in s
        assert "AUPRC" in s

    def test_metrics_to_dict(self, random_prediction):
        adj, pos, neg = random_prediction
        metrics = evaluate_grn(adj, pos, neg)
        d = metrics.to_dict()
        assert "auroc" in d
        assert "auprc" in d
        assert "f1" in d


# ── Early precision tests ─────────────────────────────────────────────────────

class TestEarlyPrecision:
    def test_perfect_top_k(self):
        """If top-3 predicted edges are all true positives, EP@3 = 1.0."""
        adj = np.zeros((N, N), dtype=np.float32)
        adj[0, 1] = 0.9
        adj[2, 3] = 0.8
        adj[4, 5] = 0.7
        true_pos = np.array([[0, 2, 4], [1, 3, 5]])
        ep = _early_precision(adj, true_pos, k=3)
        assert ep == pytest.approx(1.0)

    def test_zero_precision(self):
        """If top-k edges are all false positives, EP@k = 0."""
        adj = np.zeros((N, N), dtype=np.float32)
        adj[0, 2] = 0.9    # not a true positive
        adj[1, 3] = 0.8
        adj[5, 7] = 0.7
        true_pos = np.array([[0, 2, 4], [1, 3, 5]])
        ep = _early_precision(adj, true_pos, k=3)
        assert ep == pytest.approx(0.0)

    def test_range(self):
        rng = np.random.default_rng(0)
        adj = rng.random((N, N)).astype(np.float32)
        true_pos = np.array([[0, 1], [2, 3]])
        ep = _early_precision(adj, true_pos, k=5)
        assert 0.0 <= ep <= 1.0


# ── Causal accuracy tests ─────────────────────────────────────────────────────

class TestCausalAccuracy:
    def test_all_correct(self):
        pred = np.zeros((N, N), dtype=int)
        pred[0, 1] = 1
        pred[2, 3] = 1
        true = np.zeros((N, N), dtype=int)
        true[0, 1] = 1
        true[2, 3] = 1
        true_pos = np.array([[0, 2], [1, 3]])
        acc = _causal_accuracy(pred, true, true_pos)
        assert acc == pytest.approx(1.0)

    def test_all_wrong_direction(self):
        pred = np.zeros((N, N), dtype=int)
        pred[1, 0] = 1   # wrong direction
        pred[3, 2] = 1
        true = np.zeros((N, N), dtype=int)
        true[0, 1] = 1
        true[2, 3] = 1
        true_pos = np.array([[0, 2], [1, 3]])
        # pred has edges (1→0) and (3→2), true has (0→1) and (2→3)
        # At true_pos indices (0,1) and (2,3), pred is 0, so no TPs
        acc = _causal_accuracy(pred, true, true_pos)
        # With no TP intersections at true_pos positions, acc = 0
        assert acc == pytest.approx(0.0)

    def test_no_true_positives_gives_zero(self):
        pred = np.zeros((N, N), dtype=int)
        true = np.zeros((N, N), dtype=int)
        true_pos = np.array([[0, 2], [1, 3]])
        acc = _causal_accuracy(pred, true, true_pos)
        assert acc == pytest.approx(0.0)


# ── SHD tests ─────────────────────────────────────────────────────────────────

class TestSHD:
    def test_identical_graphs(self):
        A = np.zeros((N, N), dtype=int)
        A[0, 1] = 1
        shd = _structural_hamming_distance(A, A)
        assert shd == 0

    def test_one_extra_edge(self):
        true = np.zeros((N, N), dtype=int)
        true[0, 1] = 1
        pred = true.copy()
        pred[2, 3] = 1   # one extra edge
        shd = _structural_hamming_distance(pred, true)
        assert shd == 1

    def test_nonnegative(self):
        rng = np.random.default_rng(7)
        A = rng.integers(0, 2, size=(N, N))
        B = rng.integers(0, 2, size=(N, N))
        assert _structural_hamming_distance(A, B) >= 0
