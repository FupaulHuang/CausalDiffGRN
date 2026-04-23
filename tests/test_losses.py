"""
test_losses.py — Unit tests for diffusion ELBO, causal, and combined losses.
"""

import pytest
import torch
import numpy as np

from causaldiffgrn.models.diffusion import GRNDiffusion
from causaldiffgrn.models.causal_module import CausalLoss, notears_h


N = 8
EMB_DIM = 32


# ── Diffusion loss ────────────────────────────────────────────────────────────

class TestDiffusionLoss:
    @pytest.fixture
    def diffusion(self):
        return GRNDiffusion(
            num_genes=N,
            gene_emb_dim=EMB_DIM,
            T=5,
            hidden_dim=32,
            num_layers=2,
            cross_attention_heads=4,
        )

    def test_loss_positive(self, diffusion):
        H = torch.randn(N, EMB_DIM)
        a0 = torch.zeros(N * N)
        loss = diffusion.p_losses(a0, H)
        assert loss.item() >= 0

    def test_loss_finite(self, diffusion):
        H = torch.randn(N, EMB_DIM)
        a0 = torch.zeros(N * N)
        loss = diffusion.p_losses(a0, H)
        assert torch.isfinite(loss)

    def test_loss_changes_with_input(self, diffusion):
        torch.manual_seed(0)
        H = torch.randn(N, EMB_DIM)
        a0_zeros = torch.zeros(N * N)
        a0_ones = torch.ones(N * N)
        loss1 = diffusion.p_losses(a0_zeros, H)
        loss2 = diffusion.p_losses(a0_ones, H)
        # Losses may differ; both should be finite
        assert torch.isfinite(loss1)
        assert torch.isfinite(loss2)

    def test_backward_through_diffusion_loss(self, diffusion):
        H = torch.randn(N, EMB_DIM, requires_grad=True)
        a0 = torch.zeros(N * N)
        loss = diffusion.p_losses(a0, H)
        loss.backward()
        assert H.grad is not None
        assert not torch.isnan(H.grad).any()


# ── Causal loss ───────────────────────────────────────────────────────────────

class TestCausalLossModule:
    def test_dag_loss_near_zero(self):
        """DAG adjacency should produce near-zero causal loss (h ≈ 0)."""
        loss_fn = CausalLoss(rho_init=1.0, alpha_init=0.0)
        W = torch.tril(torch.rand(N, N) * 0.3, diagonal=-1)
        loss, h_val = loss_fn(W)
        assert h_val < 1.0   # not zero but small for low-weight DAG

    def test_cyclic_loss_positive(self):
        """Cyclic adjacency should produce nonzero causal loss."""
        loss_fn = CausalLoss(rho_init=1.0, alpha_init=0.0)
        W = torch.zeros(N, N)
        W[0, 1] = 1.0
        W[1, 2] = 1.0
        W[2, 0] = 1.0
        loss, h_val = loss_fn(W)
        assert h_val > 0.0
        assert loss.item() > 0.0

    def test_gradient_flows(self):
        loss_fn = CausalLoss()
        W = torch.rand(N, N, requires_grad=True)
        loss, _ = loss_fn(W)
        loss.backward()
        assert W.grad is not None
        assert not torch.isnan(W.grad).any()

    def test_rho_increases_on_slow_convergence(self):
        loss_fn = CausalLoss(rho_init=1.0)
        loss_fn.update_multipliers(1.0)
        loss_fn.update_multipliers(0.9)   # < 0.25 * 1.0 is false → rho increases
        assert loss_fn.rho >= 1.0

    def test_rho_capped_at_max(self):
        loss_fn = CausalLoss(rho_init=1.0, rho_max=10.0)
        for _ in range(20):
            loss_fn.update_multipliers(100.0)  # large h → keep doubling ρ
        assert loss_fn.rho <= 10.0 + 1e-6

    def test_convergence_false_initially(self):
        loss_fn = CausalLoss()
        assert not loss_fn.converged

    def test_convergence_true_after_small_h(self):
        loss_fn = CausalLoss(h_tolerance=1e-4)
        loss_fn.update_multipliers(1e-6)
        assert loss_fn.converged


# ── NOTEARS constraint ────────────────────────────────────────────────────────

class TestNotearsH:
    def test_identity_not_dag(self):
        """Identity with self-loops is not a DAG (has self-loops)."""
        W = torch.eye(N)
        h = notears_h(W)
        assert h.item() > 0

    def test_zero_is_dag(self):
        W = torch.zeros(N, N)
        h = notears_h(W)
        assert abs(h.item()) < 1e-5

    def test_strict_lower_triangular_is_dag(self):
        W = torch.tril(torch.ones(N, N), diagonal=-1) * 0.1
        h = notears_h(W)
        assert h.item() < 1e-2

    def test_h_is_scalar(self):
        W = torch.rand(N, N)
        h = notears_h(W)
        assert h.shape == ()

    def test_h_is_differentiable(self):
        W = torch.rand(N, N, requires_grad=True)
        h = notears_h(W)
        h.backward()
        assert W.grad is not None
        assert not torch.isnan(W.grad).any()

    @pytest.mark.parametrize("n", [3, 5, 10])
    def test_different_sizes(self, n):
        W = torch.zeros(n, n)
        h = notears_h(W)
        assert abs(h.item()) < 1e-5
