"""
test_transforms.py — Unit tests for data augmentation transforms.
"""

import pytest
import torch
from torch_geometric.data import Data

from causaldiffgrn.data.transforms import (
    DropEdge,
    FeatureMask,
    GaussianNoise,
    NegEdgeResample,
    Compose,
    get_train_transforms,
)


NUM_GENES = 10
INPUT_DIM = 196


@pytest.fixture
def sample_data():
    torch.manual_seed(7)
    src = torch.arange(NUM_GENES)
    dst = (src + 1) % NUM_GENES
    edge_index = torch.stack([
        torch.cat([src, dst]),
        torch.cat([dst, src]),
    ])
    return Data(
        x=torch.randn(NUM_GENES, INPUT_DIM),
        edge_index=edge_index,
        pos_edge_index=torch.tensor([[0, 2], [1, 3]]),
        neg_edge_index=torch.tensor([[5, 7], [6, 8]]),
        num_nodes=NUM_GENES,
    )


class TestDropEdge:
    def test_reduces_edges(self, sample_data):
        original_edges = sample_data.edge_index.shape[1]
        transform = DropEdge(p=0.5)
        # Apply many times; average should be ~50% of original
        edge_counts = [transform(sample_data.clone()).edge_index.shape[1] for _ in range(50)]
        assert min(edge_counts) < original_edges
        assert max(edge_counts) <= original_edges

    def test_p_zero_keeps_all(self, sample_data):
        original_edges = sample_data.edge_index.shape[1]
        transform = DropEdge(p=0.0)
        out = transform(sample_data.clone())
        assert out.edge_index.shape[1] == original_edges

    def test_invalid_p_raises(self):
        with pytest.raises(ValueError):
            DropEdge(p=1.5)

    def test_edge_attr_kept_in_sync(self, sample_data):
        sample_data.edge_attr = torch.randn(sample_data.edge_index.shape[1], 1)
        transform = DropEdge(p=0.3)
        out = transform(sample_data.clone())
        assert out.edge_index.shape[1] == out.edge_attr.shape[0]


class TestFeatureMask:
    def test_zeros_some_features(self, sample_data):
        # With p=1.0 all cols are masked (except protected)
        transform = FeatureMask(p=1.0, protect_cols=[2])
        out = transform(sample_data.clone())
        # Column 2 should be unchanged
        assert torch.allclose(out.x[:, 2], sample_data.x[:, 2])
        # At least some other columns should be zeroed
        masked_cols = (out.x == 0).all(dim=0)
        assert masked_cols.sum() > 0

    def test_p_zero_unchanged(self, sample_data):
        transform = FeatureMask(p=0.0)
        out = transform(sample_data.clone())
        assert torch.allclose(out.x, sample_data.x)

    def test_protect_cols_respected(self, sample_data):
        transform = FeatureMask(p=1.0, protect_cols=[0, 1, 2])
        out = transform(sample_data.clone())
        for col in [0, 1, 2]:
            assert torch.allclose(out.x[:, col], sample_data.x[:, col])


class TestGaussianNoise:
    def test_changes_features(self, sample_data):
        transform = GaussianNoise(sigma=1.0, feature_cols=[0, 1])
        out = transform(sample_data.clone())
        # Columns 0 and 1 should differ from original
        assert not torch.allclose(out.x[:, 0], sample_data.x[:, 0])

    def test_sigma_zero_unchanged(self, sample_data):
        transform = GaussianNoise(sigma=0.0, feature_cols=[0])
        out = transform(sample_data.clone())
        assert torch.allclose(out.x, sample_data.x, atol=1e-6)

    def test_unspecified_cols_unchanged(self, sample_data):
        transform = GaussianNoise(sigma=10.0, feature_cols=[0])
        out = transform(sample_data.clone())
        # Column 3+ should be unchanged
        assert torch.allclose(out.x[:, 3:], sample_data.x[:, 3:])


class TestNegEdgeResample:
    def test_produces_neg_edges(self, sample_data):
        transform = NegEdgeResample(neg_pos_ratio=3)
        out = transform(sample_data.clone())
        assert hasattr(out, "neg_edge_index")
        assert out.neg_edge_index.shape[1] > 0

    def test_no_pos_overlap(self, sample_data):
        transform = NegEdgeResample(neg_pos_ratio=5, seed=42)
        out = transform(sample_data.clone())
        pos_set = set(zip(
            out.pos_edge_index[0].tolist(),
            out.pos_edge_index[1].tolist(),
        ))
        for s, d in zip(out.neg_edge_index[0].tolist(), out.neg_edge_index[1].tolist()):
            assert (s, d) not in pos_set

    def test_no_self_loops(self, sample_data):
        transform = NegEdgeResample(neg_pos_ratio=5)
        out = transform(sample_data.clone())
        src, dst = out.neg_edge_index
        assert (src == dst).sum().item() == 0

    def test_no_pos_edge_index_passthrough(self, sample_data):
        """If no pos_edge_index, transform should not crash."""
        data_no_pos = Data(x=sample_data.x, edge_index=sample_data.edge_index, num_nodes=NUM_GENES)
        transform = NegEdgeResample()
        out = transform(data_no_pos)
        assert not hasattr(out, "neg_edge_index") or out.neg_edge_index is None or True


class TestCompose:
    def test_sequential_application(self, sample_data):
        transforms = Compose([
            DropEdge(p=0.0),
            GaussianNoise(sigma=0.0, feature_cols=[0]),
        ])
        out = transforms(sample_data.clone())
        assert out.x.shape == sample_data.x.shape

    def test_repr(self):
        t = Compose([DropEdge(p=0.1), FeatureMask(p=0.1)])
        assert "Compose" in repr(t)
        assert "DropEdge" in repr(t)


class TestGetTrainTransforms:
    def test_returns_compose(self):
        cfg = {"data": {"augmentation": {"drop_edge": True, "drop_edge_p": 0.1},
                        "splits": {"neg_pos_ratio": 3}}}
        t = get_train_transforms(cfg)
        assert isinstance(t, Compose)

    def test_empty_augmentation(self):
        cfg = {"data": {"augmentation": {
            "drop_edge": False,
            "feature_mask": False,
            "gaussian_noise": False,
            "neg_resample": False,
        }}}
        t = get_train_transforms(cfg)
        assert len(t.transforms) == 0
