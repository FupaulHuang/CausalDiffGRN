"""
test_models.py — Unit tests for GCTEncoder, GRNDiffusion, CausalModule, and CausalDiffGRN.
"""

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from causaldiffgrn.models.gct_encoder import GCTEncoder
from causaldiffgrn.models.diffusion import GRNDiffusion, cosine_beta_schedule
from causaldiffgrn.models.causal_module import (
    CausalLoss,
    notears_h,
    estimate_causal_order_lingam,
    causal_order_to_mask,
)
from causaldiffgrn.models.causaldiffgrn import CausalDiffGRN


# ── Shared fixtures ───────────────────────────────────────────────────────────

N = 10   # small gene count for fast tests
D = 30   # cells
INPUT_DIM = 196
EMB_DIM = 64
HIDDEN_DIM = 64


@pytest.fixture
def small_data():
    """Synthetic PyG Data object for 10 genes."""
    torch.manual_seed(42)
    x = torch.randn(N, INPUT_DIM)
    # Ring graph
    src = torch.arange(N)
    dst = (torch.arange(N) + 1) % N
    edge_index = torch.stack([
        torch.cat([src, dst]),
        torch.cat([dst, src]),
    ])
    pos_src = torch.tensor([0, 2, 4])
    pos_dst = torch.tensor([1, 3, 5])
    neg_src = torch.tensor([1, 3, 7])
    neg_dst = torch.tensor([6, 8, 9])
    return Data(
        x=x,
        edge_index=edge_index,
        pos_edge_index=torch.stack([pos_src, pos_dst]),
        neg_edge_index=torch.stack([neg_src, neg_dst]),
        num_nodes=N,
    )


@pytest.fixture
def gct_encoder():
    return GCTEncoder(
        input_dim=INPUT_DIM,
        hidden_dim=HIDDEN_DIM,
        output_dim=EMB_DIM,
        num_gat_layers=2,
        gat_heads=4,
        num_transformer_layers=1,
        transformer_nhead=4,
        transformer_ffn_dim=128,
    )


# ── GCTEncoder tests ──────────────────────────────────────────────────────────

class TestGCTEncoder:
    def test_output_shape(self, small_data, gct_encoder):
        H = gct_encoder(small_data.x, small_data.edge_index)
        assert H.shape == (N, EMB_DIM)

    def test_output_dtype(self, small_data, gct_encoder):
        H = gct_encoder(small_data.x, small_data.edge_index)
        assert H.dtype == torch.float32

    def test_no_nan(self, small_data, gct_encoder):
        H = gct_encoder(small_data.x, small_data.edge_index)
        assert not torch.isnan(H).any(), "GCTEncoder output contains NaN."

    def test_gradient_flow(self, small_data, gct_encoder):
        H = gct_encoder(small_data.x, small_data.edge_index)
        loss = H.sum()
        loss.backward()
        # At least one parameter should have a gradient
        grads = [p.grad for p in gct_encoder.parameters() if p.grad is not None]
        assert len(grads) > 0, "No gradients computed through GCTEncoder."

    def test_different_inputs_different_outputs(self, small_data, gct_encoder):
        H1 = gct_encoder(small_data.x, small_data.edge_index)
        H2 = gct_encoder(small_data.x * 2, small_data.edge_index)
        assert not torch.allclose(H1, H2), "Different inputs should produce different outputs."


# ── GRNDiffusion tests ────────────────────────────────────────────────────────

class TestGRNDiffusion:
    @pytest.fixture
    def diffusion(self):
        return GRNDiffusion(
            num_genes=N,
            gene_emb_dim=EMB_DIM,
            T=10,       # very short for testing
            hidden_dim=32,
            num_layers=2,
            cross_attention_heads=4,
        )

    @pytest.fixture
    def H(self):
        return torch.randn(N, EMB_DIM)

    def test_noise_schedule_range(self):
        betas = cosine_beta_schedule(100)
        assert betas.shape == (100,)
        assert (betas > 0).all()
        assert (betas < 1).all()

    def test_q_sample_shape(self, diffusion):
        a0 = torch.zeros(N * N)
        t = torch.tensor([5])
        a_t, noise = diffusion.q_sample(a0, t)
        assert a_t.shape == (N * N,)
        assert noise.shape == (N * N,)

    def test_p_losses_scalar(self, diffusion, H):
        a0 = torch.zeros(N * N)
        loss = diffusion.p_losses(a0, H)
        assert loss.shape == ()
        assert loss.item() > 0

    def test_p_losses_gradient(self, diffusion, H):
        a0 = torch.zeros(N * N)
        loss = diffusion.p_losses(a0, H)
        loss.backward()
        grads = [p.grad for p in diffusion.parameters() if p.grad is not None]
        assert len(grads) > 0

    def test_sample_shape(self, diffusion, H):
        with torch.no_grad():
            sample = diffusion.sample(H)
        assert sample.shape == (N, N)

    def test_sample_no_nan(self, diffusion, H):
        with torch.no_grad():
            sample = diffusion.sample(H)
        assert not torch.isnan(sample).any()


# ── Causal module tests ───────────────────────────────────────────────────────

class TestNotears:
    def test_dag_gives_zero(self):
        """A lower-triangular matrix (strict DAG) should give h ≈ 0."""
        W = torch.tril(torch.ones(5, 5), diagonal=-1) * 0.5
        h = notears_h(W)
        assert h.item() < 1e-3, f"Expected h ≈ 0 for DAG, got {h.item():.6f}"

    def test_cycle_gives_nonzero(self):
        """A matrix with a cycle should give h > 0."""
        W = torch.zeros(4, 4)
        W[0, 1] = 1.0
        W[1, 2] = 1.0
        W[2, 0] = 1.0   # creates a cycle
        h = notears_h(W)
        assert h.item() > 0.1, f"Expected h > 0 for cyclic graph, got {h.item():.6f}"

    def test_zero_matrix(self):
        """Empty graph is a DAG: h(0) = 0."""
        W = torch.zeros(5, 5)
        h = notears_h(W)
        assert abs(h.item()) < 1e-6


class TestCausalLoss:
    def test_loss_positive(self):
        loss_fn = CausalLoss(rho_init=1.0)
        W = torch.rand(5, 5)
        loss, h_val = loss_fn(W)
        assert loss.item() >= 0

    def test_multiplier_update(self):
        loss_fn = CausalLoss(rho_init=1.0, alpha_init=0.0)
        loss_fn.update_multipliers(h_val=1.0)
        assert loss_fn.alpha > 0, "Alpha should increase after update."

    def test_convergence_flag(self):
        loss_fn = CausalLoss(h_tolerance=1e-4)
        loss_fn.update_multipliers(h_val=1e-5)
        assert loss_fn.converged

    def test_gradient_flows_through_loss(self):
        loss_fn = CausalLoss()
        W = torch.rand(5, 5, requires_grad=True)
        loss, _ = loss_fn(W)
        loss.backward()
        assert W.grad is not None


class TestCausalOrderMask:
    def test_mask_shape(self):
        order = [2, 0, 3, 1]
        mask = causal_order_to_mask(order, N=4)
        assert mask.shape == (4, 4)

    def test_mask_lower_triangular_structure(self):
        """Gene earlier in causal order can regulate later genes."""
        order = [0, 1, 2, 3]
        mask = causal_order_to_mask(order, N=4)
        # 0 → 1, 2, 3 should be allowed
        assert mask[0, 1] == 1.0
        assert mask[0, 2] == 1.0
        # 1 → 0 should NOT be allowed (0 comes first)
        assert mask[1, 0] == 0.0


# ── Full model tests ──────────────────────────────────────────────────────────

class TestCausalDiffGRN:
    @pytest.fixture
    def model(self):
        return CausalDiffGRN(
            num_genes=N,
            encoder_cfg={
                "input_dim": INPUT_DIM,
                "hidden_dim": HIDDEN_DIM,
                "output_dim": EMB_DIM,
                "num_gat_layers": 2,
                "gat_heads": 4,
                "num_transformer_layers": 1,
                "transformer_nhead": 4,
                "transformer_ffn_dim": 64,
            },
            diffusion_cfg={
                "T": 5,
                "hidden_dim": 32,
                "num_layers": 2,
                "cross_attention_heads": 4,
            },
            causal_cfg={},
        )

    def test_forward_supervised_only(self, model, small_data):
        losses = model(small_data, compute_diffusion=False, compute_causal=False)
        assert "total_loss" in losses
        assert losses["total_loss"].item() > 0

    def test_forward_with_diffusion(self, model, small_data):
        losses = model(small_data, compute_diffusion=True, compute_causal=False)
        assert "loss_diffusion" in losses
        assert not torch.isnan(losses["total_loss"])

    def test_forward_with_causal(self, model, small_data):
        losses = model(small_data, compute_diffusion=False, compute_causal=True)
        assert "loss_causal" in losses

    def test_predict_grn_shape(self, model, small_data):
        model.eval()
        with torch.no_grad():
            adj = model.predict_grn(small_data, n_samples=2)
        assert adj.shape == (N, N)

    def test_predict_grn_no_self_loops(self, model, small_data):
        model.eval()
        with torch.no_grad():
            adj = model.predict_grn(small_data, n_samples=2)
        diag = adj.diagonal()
        assert (diag == 0).all(), "Self-loops should be zeroed out."

    def test_predict_grn_range(self, model, small_data):
        model.eval()
        with torch.no_grad():
            adj = model.predict_grn(small_data, n_samples=2)
        assert adj.min().item() >= 0.0 - 1e-5
        assert adj.max().item() <= 1.0 + 1e-5

    def test_total_loss_backward(self, model, small_data):
        losses = model(small_data, compute_diffusion=True, compute_causal=False)
        losses["total_loss"].backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(grads) > 0, "No gradients from total_loss."
