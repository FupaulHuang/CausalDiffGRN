"""
trainer.py

PyTorch Lightning LightningModule for CausalDiffGRN training.

Handles:
  - Three-phase training curriculum (supervised → +diffusion → +causal)
  - Augmented Lagrangian multiplier updates
  - Validation metrics logging
  - Optimizer and LR scheduler setup
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import pytorch_lightning as pl

from causaldiffgrn.models.causaldiffgrn import CausalDiffGRN
from causaldiffgrn.evaluation.metrics import evaluate_grn

logger = logging.getLogger(__name__)


class CausalDiffGRNTrainer(pl.LightningModule):
    """
    PyTorch Lightning module for CausalDiffGRN.

    Args:
        model:          Instantiated CausalDiffGRN model.
        cfg:            Full config dict (from YAML).
    """

    def __init__(self, model: CausalDiffGRN, cfg: dict):
        super().__init__()
        self.model = model
        self.cfg = cfg

        train_cfg = cfg.get("training", {})
        loss_cfg = train_cfg.get("loss", {})
        curriculum_cfg = train_cfg.get("curriculum", {})

        self.lambda_diffusion = loss_cfg.get("lambda_diffusion", 1.0)
        self.lambda_causal = loss_cfg.get("lambda_causal", 0.5)
        self.lambda_supervised = loss_cfg.get("lambda_supervised", 1.0)

        self.phase1_end = curriculum_cfg.get("phase1_end", 10)
        self.phase2_end = curriculum_cfg.get("phase2_end", 30)
        self.phase3_start = curriculum_cfg.get("phase3_start", 31)

        self.causal_update_interval = (
            cfg.get("model", {}).get("causal", {}).get("update_interval", 5)
        )

        self._h_accumulator: list[float] = []
        self.save_hyperparameters(cfg, ignore=["model"])

    # ── Curriculum helpers ─────────────────────────────────────────────────

    @property
    def _compute_diffusion(self) -> bool:
        return self.current_epoch >= self.phase1_end

    @property
    def _compute_causal(self) -> bool:
        return self.current_epoch >= self.phase3_start

    @property
    def _effective_lambda_diffusion(self) -> float:
        if not self._compute_diffusion:
            return 0.0
        # Linear warm-up over 10 epochs
        ramp_epochs = max(1, self.phase2_end - self.phase1_end)
        progress = min(1.0, (self.current_epoch - self.phase1_end) / ramp_epochs)
        return self.lambda_diffusion * progress

    # ── Training step ──────────────────────────────────────────────────────

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        losses = self.model(
            batch,
            lambda_diffusion=self._effective_lambda_diffusion,
            lambda_causal=self.lambda_causal if self._compute_causal else 0.0,
            lambda_supervised=self.lambda_supervised,
            compute_diffusion=self._compute_diffusion,
            compute_causal=self._compute_causal,
        )

        total = losses["total_loss"]
        h_val = losses.get("h_val", torch.tensor(0.0)).item()
        self._h_accumulator.append(h_val)

        self.log("train/loss", total, prog_bar=True, on_step=True, on_epoch=True)
        self.log("train/phase", float(1 + self._compute_diffusion + self._compute_causal))

        for key in ["loss_supervised", "loss_diffusion", "loss_causal"]:
            if key in losses:
                self.log(f"train/{key}", losses[key], on_step=False, on_epoch=True)

        self.log("train/h_val", h_val, on_step=False, on_epoch=True)
        return total

    # ── Validation step ────────────────────────────────────────────────────

    def validation_step(self, batch: Any, batch_idx: int) -> None:
        with torch.no_grad():
            pred_adj = self.model.predict_grn(batch, n_samples=3)

        if not hasattr(batch, "pos_edge_index") or not hasattr(batch, "neg_edge_index"):
            return

        metrics = evaluate_grn(
            pred_adj=pred_adj,
            true_pos_edges=batch.pos_edge_index.cpu().numpy(),
            true_neg_edges=batch.neg_edge_index.cpu().numpy(),
        )

        self.log("val/auroc", metrics.auroc, prog_bar=True)
        self.log("val/auprc", metrics.auprc, prog_bar=True)
        self.log("val/f1", metrics.f1)
        self.log("val/ep50", metrics.early_precision_50)
        self.log("val/ep100", metrics.early_precision_100)

    # ── Epoch end: update Lagrangian multipliers ───────────────────────────

    def on_train_epoch_end(self) -> None:
        if self._compute_causal and self._h_accumulator:
            mean_h = sum(self._h_accumulator) / len(self._h_accumulator)
            if (self.current_epoch - self.phase3_start) % self.causal_update_interval == 0:
                self.model.causal_loss_fn.update_multipliers(mean_h)
                logger.info(
                    f"Epoch {self.current_epoch}: Lagrangian update. "
                    f"h={mean_h:.6f}, ρ={self.model.causal_loss_fn.rho:.2e}"
                )

            if self.model.causal_loss_fn.converged:
                logger.info("DAG constraint converged. Causal module satisfied.")

        self._h_accumulator.clear()

    # ── Optimizer and scheduler ────────────────────────────────────────────

    def configure_optimizers(self):
        opt_cfg = self.cfg.get("training", {}).get("optimizer", {})
        sched_cfg = self.cfg.get("training", {}).get("scheduler", {})

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=opt_cfg.get("lr", 1e-4),
            weight_decay=opt_cfg.get("weight_decay", 1e-5),
            betas=tuple(opt_cfg.get("betas", [0.9, 0.999])),
        )

        max_epochs = self.cfg.get("training", {}).get("max_epochs", 200)
        warmup = sched_cfg.get("warmup_epochs", 10)
        min_lr = sched_cfg.get("min_lr", 1e-6)

        def lr_lambda(epoch: int) -> float:
            if epoch < warmup:
                return (epoch + 1) / warmup
            progress = (epoch - warmup) / max(1, max_epochs - warmup)
            cosine = 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)).item())
            min_ratio = min_lr / opt_cfg.get("lr", 1e-4)
            return max(min_ratio, cosine)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }
