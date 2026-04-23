"""
test_scheduler.py — Unit tests for LR scheduler and LagrangianScheduler.
"""

import math
import pytest
import torch
from torch.optim import AdamW

from causaldiffgrn.training.scheduler import (
    get_cosine_with_warmup_scheduler,
    get_linear_warmup_scheduler,
    LagrangianScheduler,
    get_noise_schedule,
)


@pytest.fixture
def optimizer():
    params = [torch.nn.Parameter(torch.zeros(1))]
    return AdamW(params, lr=1e-3)


class TestCosineWarmupScheduler:
    def test_warmup_increases_lr(self, optimizer):
        scheduler = get_cosine_with_warmup_scheduler(
            optimizer, num_warmup_steps=5, num_training_steps=20
        )
        lrs = []
        for _ in range(5):
            lrs.append(scheduler.get_last_lr()[0])
            scheduler.step()
        assert lrs[-1] > lrs[0], "LR should increase during warmup."

    def test_decays_after_warmup(self, optimizer):
        scheduler = get_cosine_with_warmup_scheduler(
            optimizer, num_warmup_steps=2, num_training_steps=10
        )
        # Skip past warmup
        for _ in range(3):
            scheduler.step()
        lr_post_warmup = scheduler.get_last_lr()[0]
        for _ in range(5):
            scheduler.step()
        lr_end = scheduler.get_last_lr()[0]
        assert lr_end <= lr_post_warmup, "LR should decay after warmup."

    def test_min_lr_floor(self, optimizer):
        scheduler = get_cosine_with_warmup_scheduler(
            optimizer, num_warmup_steps=2, num_training_steps=10, min_lr_ratio=0.1
        )
        for _ in range(10):
            scheduler.step()
        final_lr = scheduler.get_last_lr()[0]
        assert final_lr >= 1e-3 * 0.1 - 1e-9

    def test_zero_steps_returns_zero(self, optimizer):
        """At step 0 with warmup, LR should be near zero."""
        scheduler = get_cosine_with_warmup_scheduler(
            optimizer, num_warmup_steps=10, num_training_steps=100
        )
        lr_0 = scheduler.get_last_lr()[0]
        assert lr_0 < 1e-3 * 0.2


class TestLinearWarmupScheduler:
    def test_warmup_phase(self, optimizer):
        scheduler = get_linear_warmup_scheduler(optimizer, num_warmup_steps=5)
        lrs = []
        for _ in range(5):
            lrs.append(scheduler.get_last_lr()[0])
            scheduler.step()
        assert lrs[-1] >= lrs[0]

    def test_constant_after_warmup(self, optimizer):
        scheduler = get_linear_warmup_scheduler(optimizer, num_warmup_steps=3)
        for _ in range(3):
            scheduler.step()
        lr_3 = scheduler.get_last_lr()[0]
        scheduler.step()
        lr_4 = scheduler.get_last_lr()[0]
        assert abs(lr_4 - lr_3) < 1e-9


class TestLagrangianScheduler:
    def test_initial_state(self):
        s = LagrangianScheduler()
        assert s.rho == 1.0
        assert s.alpha == 0.0
        assert not s.converged

    def test_alpha_increases_with_positive_h(self):
        s = LagrangianScheduler(update_interval=1, rho_init=1.0)
        s.record_h(0.5)
        s.step()
        assert s.alpha > 0.0

    def test_rho_scales_on_slow_convergence(self):
        s = LagrangianScheduler(update_interval=1, rho_init=1.0, rho_scale=10.0)
        s.record_h(1.0)
        s.step()          # prev_h = 1.0
        s.record_h(0.9)   # 0.9 > 0.25 * 1.0 → ρ should scale
        s.step()
        assert s.rho > 1.0

    def test_rho_capped_at_max(self):
        s = LagrangianScheduler(update_interval=1, rho_init=1.0, rho_scale=10.0, rho_max=50.0)
        for _ in range(10):
            s.record_h(100.0)
            s.step()
        assert s.rho <= 50.0 + 1e-9

    def test_convergence_flag(self):
        s = LagrangianScheduler(update_interval=1, h_tolerance=1e-3)
        s.record_h(1e-5)
        s.step()
        assert s.converged

    def test_no_step_without_records(self):
        s = LagrangianScheduler(update_interval=1)
        alpha_before = s.alpha
        updated = s.step()
        assert not updated
        assert s.alpha == alpha_before

    def test_state_dict_roundtrip(self):
        s = LagrangianScheduler(update_interval=1)
        s.record_h(0.5)
        s.step()
        state = s.state_dict()
        s2 = LagrangianScheduler()
        s2.load_state_dict(state)
        assert s2.rho == s.rho
        assert s2.alpha == s.alpha


class TestNoiseSchedule:
    def test_linear_shape(self):
        betas = get_noise_schedule("linear", T=100)
        assert betas.shape == (100,)

    def test_cosine_shape(self):
        betas = get_noise_schedule("cosine", T=100)
        assert betas.shape == (100,)

    def test_linear_range(self):
        betas = get_noise_schedule("linear", T=100, beta_start=1e-4, beta_end=0.02)
        assert betas[0].item() == pytest.approx(1e-4, rel=1e-3)
        assert betas[-1].item() == pytest.approx(0.02, rel=1e-3)

    def test_cosine_monotone(self):
        betas = get_noise_schedule("cosine", T=100)
        # Cosine schedule is not strictly monotone but should be generally increasing
        assert betas.max() > betas.min()

    def test_invalid_schedule_raises(self):
        with pytest.raises(ValueError):
            get_noise_schedule("quadratic", T=50)
