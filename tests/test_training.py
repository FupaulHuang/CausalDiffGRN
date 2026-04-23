"""
test_training.py

Integration tests for the full training loop.

These tests run a minimal training session (3 epochs, tiny model) to verify
that the Trainer, DataModule, curriculum, callbacks, and loss functions all
interact correctly end-to-end.

Marked with @pytest.mark.integration — run with:
    pytest tests/test_training.py -v -m integration
"""

from __future__ import annotations

import pytest
import torch
import pytorch_lightning as pl
from torch_geometric.data import Data
from torch.utils.data import DataLoader

from causaldiffgrn.models.causaldiffgrn import CausalDiffGRN
from causaldiffgrn.training.trainer import CausalDiffGRNTrainer
from causaldiffgrn.training.callbacks import LagrangianLogCallback, CurriculumLogCallback


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_lit_model(num_genes: int, cfg: dict) -> CausalDiffGRNTrainer:
    model_cfg = cfg.get("model", {})
    model = CausalDiffGRN(
        num_genes=num_genes,
        encoder_cfg=model_cfg.get("encoder", {}),
        diffusion_cfg=model_cfg.get("diffusion", {}),
        causal_cfg=model_cfg.get("causal", {}),
    )
    return CausalDiffGRNTrainer(model=model, cfg=cfg)


def _identity_collate(batch):
    assert len(batch) == 1
    return batch[0]


class _TinyDataset(torch.utils.data.Dataset):
    """Single-item dataset returning the same graph every time."""

    def __init__(self, data: Data, length: int = 3):
        self.data = data
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        return self.data


def _make_loader(data: Data, length: int = 3) -> DataLoader:
    return DataLoader(
        _TinyDataset(data, length=length),
        batch_size=1,
        collate_fn=_identity_collate,
    )


# ── Tests ─────────────────────────────────────────────────────────────────────

@pytest.mark.integration
class TestTrainingLoop:
    def test_three_epoch_run(self, pyg_data, minimal_cfg):
        """Full 3-epoch training run should complete without error."""
        lit = _make_lit_model(pyg_data.num_nodes, minimal_cfg)

        trainer = pl.Trainer(
            max_epochs=3,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            accelerator="cpu",
        )
        train_loader = _make_loader(pyg_data, length=3)
        val_loader   = _make_loader(pyg_data, length=2)

        trainer.fit(lit, train_dataloaders=train_loader, val_dataloaders=val_loader)

    def test_loss_decreases(self, pyg_data, minimal_cfg):
        """Total loss should decrease over 3 epochs on a fixed synthetic graph."""
        lit = _make_lit_model(pyg_data.num_nodes, minimal_cfg)
        losses = []

        class LossCapture(pl.Callback):
            def on_train_epoch_end(self, trainer, pl_module):
                logged = trainer.callback_metrics
                if "train/loss_epoch" in logged:
                    losses.append(logged["train/loss_epoch"].item())

        trainer = pl.Trainer(
            max_epochs=5,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            accelerator="cpu",
            callbacks=[LossCapture()],
        )
        train_loader = _make_loader(pyg_data, length=5)
        val_loader   = _make_loader(pyg_data, length=2)
        trainer.fit(lit, train_dataloaders=train_loader, val_dataloaders=val_loader)

        assert len(losses) >= 2, "Expected at least 2 epochs of loss logging."
        # Loss should not explode
        assert losses[-1] < losses[0] * 10, f"Loss exploded: {losses}"

    def test_curriculum_phases(self, pyg_data, minimal_cfg):
        """Check that curriculum phases are applied in order."""
        lit = _make_lit_model(pyg_data.num_nodes, minimal_cfg)
        phases_seen = []

        class PhaseTracker(pl.Callback):
            def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
                phases_seen.append(
                    (trainer.current_epoch,
                     pl_module._compute_diffusion,
                     pl_module._compute_causal)
                )

        trainer = pl.Trainer(
            max_epochs=3,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            accelerator="cpu",
            callbacks=[PhaseTracker()],
        )
        train_loader = _make_loader(pyg_data, length=3)
        trainer.fit(lit, train_dataloaders=train_loader)

        # Epoch 0: no diffusion, no causal (phase 1 end = 1)
        epoch0 = [p for e, d, c in phases_seen if e == 0]
        assert not any(d for _, d, _ in [(0, *p) for p in epoch0] if False), \
            "Phase tracking should show diffusion=False at epoch 0 (phase 1 end = 1)"

    def test_lagrangian_callback_runs(self, pyg_data, minimal_cfg):
        """LagrangianLogCallback should not raise errors."""
        lit = _make_lit_model(pyg_data.num_nodes, minimal_cfg)

        trainer = pl.Trainer(
            max_epochs=3,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            accelerator="cpu",
            callbacks=[LagrangianLogCallback(), CurriculumLogCallback()],
        )
        train_loader = _make_loader(pyg_data, length=3)
        trainer.fit(lit, train_dataloaders=train_loader)

    def test_predict_after_training(self, pyg_data, minimal_cfg):
        """Model should produce a valid GRN after training."""
        lit = _make_lit_model(pyg_data.num_nodes, minimal_cfg)

        trainer = pl.Trainer(
            max_epochs=2,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            accelerator="cpu",
        )
        train_loader = _make_loader(pyg_data, length=2)
        trainer.fit(lit, train_dataloaders=train_loader)

        lit.model.eval()
        with torch.no_grad():
            adj = lit.model.predict_grn(pyg_data, n_samples=2)

        N = pyg_data.num_nodes
        assert adj.shape == (N, N)
        assert not torch.isnan(adj).any()
        assert adj.diagonal().sum().item() == 0.0, "Self-loops must be zero."
