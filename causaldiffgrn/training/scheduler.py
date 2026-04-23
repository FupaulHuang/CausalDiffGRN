"""
scheduler.py

Learning rate and noise schedule utilities for CausalDiffGRN.

Provides:
  - WarmupCosineScheduler — cosine decay with linear warm-up (used for optimizer LR)
  - LagrangianScheduler   — dynamic update schedule for augmented Lagrangian multipliers
  - get_noise_schedule    — helper to return β_t arrays for diffusion
"""

from __future__ import annotations

import math
import torch
from torch.optim.lr_scheduler import LambdaLR
from torch.optim import Optimizer


# ── Cosine LR with linear warm-up ─────────────────────────────────────────────

def get_cosine_with_warmup_scheduler(
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    num_cycles: float = 0.5,
    min_lr_ratio: float = 0.0,
    last_epoch: int = -1,
) -> LambdaLR:
    """
    Create a cosine annealing LR scheduler with a linear warm-up phase.

    During warm-up (steps 0 → num_warmup_steps), LR increases linearly
    from 0 to the optimizer's base LR.

    After warm-up, LR follows a cosine decay from base_lr down to
    min_lr_ratio * base_lr.

    Args:
        optimizer:            The optimizer to schedule.
        num_warmup_steps:     Number of linear warm-up steps.
        num_training_steps:   Total training steps.
        num_cycles:           Number of cosine cycles (default 0.5 = half-cycle).
        min_lr_ratio:         Minimum LR as a fraction of base LR.
        last_epoch:           For resuming training.

    Returns:
        LambdaLR scheduler instance.
    """
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / max(1, num_warmup_steps)

        progress = float(current_step - num_warmup_steps) / max(
            1, num_training_steps - num_warmup_steps
        )
        cosine_val = max(
            0.0,
            0.5 * (1.0 + math.cos(math.pi * num_cycles * 2.0 * progress))
        )
        return max(min_lr_ratio, cosine_val)

    return LambdaLR(optimizer, lr_lambda, last_epoch=last_epoch)


def get_linear_warmup_scheduler(
    optimizer: Optimizer,
    num_warmup_steps: int,
    last_epoch: int = -1,
) -> LambdaLR:
    """
    Linear warm-up only scheduler. Ramps from 0 to base LR over
    num_warmup_steps, then holds constant.
    """
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / max(1, num_warmup_steps)
        return 1.0

    return LambdaLR(optimizer, lr_lambda, last_epoch=last_epoch)


def build_scheduler(
    optimizer: Optimizer,
    cfg: dict,
    steps_per_epoch: int = 1,
) -> dict:
    """
    Build the LR scheduler from the training config dict.

    Returns a dict formatted for PyTorch Lightning's configure_optimizers().

    Args:
        optimizer:        The optimizer instance.
        cfg:              Full training config dict.
        steps_per_epoch:  Used to convert epoch-based config to step-based.

    Returns:
        Dict with 'scheduler', 'interval', 'frequency' keys.
    """
    sched_cfg = cfg.get("training", {}).get("scheduler", {})
    name = sched_cfg.get("name", "cosine_with_warmup")
    warmup_epochs = sched_cfg.get("warmup_epochs", 10)
    max_epochs = cfg.get("training", {}).get("max_epochs", 200)
    min_lr = sched_cfg.get("min_lr", 1e-6)
    base_lr = cfg.get("training", {}).get("optimizer", {}).get("lr", 1e-4)
    min_lr_ratio = min_lr / max(base_lr, 1e-12)

    num_warmup_steps = warmup_epochs * steps_per_epoch
    num_training_steps = max_epochs * steps_per_epoch

    if name == "cosine_with_warmup":
        scheduler = get_cosine_with_warmup_scheduler(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
            min_lr_ratio=min_lr_ratio,
        )
        interval = "step"
    elif name == "linear_warmup":
        scheduler = get_linear_warmup_scheduler(optimizer, num_warmup_steps)
        interval = "step"
    else:
        raise ValueError(f"Unknown scheduler: {name}. Choose: cosine_with_warmup, linear_warmup")

    return {
        "scheduler": scheduler,
        "interval": interval,
        "frequency": 1,
        "name": f"lr/{name}",
    }


# ── Noise schedule helpers ────────────────────────────────────────────────────

def get_noise_schedule(
    schedule: str,
    T: int,
    beta_start: float = 1e-4,
    beta_end: float = 0.02,
) -> torch.Tensor:
    """
    Return β_t values for a DDPM noise schedule.

    Args:
        schedule:   'linear' or 'cosine'.
        T:          Number of diffusion timesteps.
        beta_start: Starting beta (for linear schedule).
        beta_end:   Ending beta (for linear schedule).

    Returns:
        (T,) tensor of β_t values.
    """
    if schedule == "linear":
        return torch.linspace(beta_start, beta_end, T)
    elif schedule == "cosine":
        from causaldiffgrn.models.diffusion import cosine_beta_schedule
        return cosine_beta_schedule(T)
    else:
        raise ValueError(f"Unknown noise schedule: {schedule}. Choose: linear, cosine")


# ── Augmented Lagrangian update schedule ──────────────────────────────────────

class LagrangianScheduler:
    """
    Schedule for augmented Lagrangian multiplier updates.

    Tracks the history of h(W) values and determines when to:
      1. Update α (every update_interval epochs)
      2. Increase ρ (when h is not decreasing fast enough)
      3. Signal convergence (when h < h_tolerance)

    This is a stateful object maintained by the Trainer.

    Args:
        update_interval:   Epochs between multiplier updates.
        rho_init:          Initial penalty coefficient.
        rho_scale:         Factor to multiply ρ by when convergence is slow.
        rho_max:           Maximum allowed ρ.
        h_tolerance:       Convergence threshold for h(W).
        h_progress_thresh: h must decrease by this factor to avoid ρ scaling.
    """

    def __init__(
        self,
        update_interval: int = 5,
        rho_init: float = 1.0,
        rho_scale: float = 10.0,
        rho_max: float = 1e10,
        h_tolerance: float = 1e-8,
        h_progress_thresh: float = 0.25,
    ):
        self.update_interval = update_interval
        self.rho = rho_init
        self.alpha = 0.0
        self.rho_scale = rho_scale
        self.rho_max = rho_max
        self.h_tolerance = h_tolerance
        self.h_progress_thresh = h_progress_thresh

        self._epoch_h_vals: list[float] = []
        self._prev_h: float | None = None
        self._epoch_counter: int = 0

    def record_h(self, h_val: float) -> None:
        """Record a h(W) value from one training step."""
        self._epoch_h_vals.append(h_val)

    def step(self) -> bool:
        """
        Called at the end of each epoch.

        Returns True if multipliers were updated this epoch.
        """
        self._epoch_counter += 1

        if not self._epoch_h_vals:
            return False

        mean_h = sum(self._epoch_h_vals) / len(self._epoch_h_vals)
        self._epoch_h_vals.clear()

        if self._epoch_counter % self.update_interval != 0:
            return False

        # Update α
        self.alpha = self.alpha + self.rho * mean_h

        # Scale ρ if h is not decreasing fast enough
        if self._prev_h is not None:
            if mean_h > self.h_progress_thresh * self._prev_h:
                self.rho = min(self.rho * self.rho_scale, self.rho_max)

        self._prev_h = mean_h
        return True

    @property
    def converged(self) -> bool:
        """True if the DAG constraint is approximately satisfied."""
        return self._prev_h is not None and abs(self._prev_h) < self.h_tolerance

    def state_dict(self) -> dict:
        return {
            "rho": self.rho,
            "alpha": self.alpha,
            "_prev_h": self._prev_h,
            "_epoch_counter": self._epoch_counter,
        }

    def load_state_dict(self, state: dict) -> None:
        self.rho = state["rho"]
        self.alpha = state["alpha"]
        self._prev_h = state["_prev_h"]
        self._epoch_counter = state["_epoch_counter"]
