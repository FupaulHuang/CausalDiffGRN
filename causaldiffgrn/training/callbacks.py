"""
callbacks.py

Custom PyTorch Lightning callbacks for CausalDiffGRN training.

Includes:
  - GRNVisualizationCallback  — saves adjacency heatmap + edge list each N epochs
  - LagrangianLogCallback     — logs augmented Lagrangian multiplier values
  - CurriculumLogCallback     — logs the current training phase
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytorch_lightning as pl
import torch

logger = logging.getLogger(__name__)


class GRNVisualizationCallback(pl.Callback):
    """
    Periodically save a predicted GRN heatmap and edge list during training.

    Useful for visual sanity-checking of training progress.

    Args:
        every_n_epochs: Save every N validation epochs.
        output_dir:     Directory to save images and edge CSVs.
        threshold:      Edge binarization threshold for visualization.
        n_samples:      Diffusion ensemble samples (low for speed during training).
    """

    def __init__(
        self,
        every_n_epochs: int = 10,
        output_dir: str = "outputs/viz/",
        threshold: float = 0.5,
        n_samples: int = 3,
    ):
        super().__init__()
        self.every_n_epochs = every_n_epochs
        self.output_dir = Path(output_dir)
        self.threshold = threshold
        self.n_samples = n_samples

    def on_validation_epoch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        epoch = trainer.current_epoch
        if epoch % self.every_n_epochs != 0:
            return

        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Get the first validation batch for visualization
        val_loader = trainer.val_dataloaders
        if val_loader is None:
            return

        try:
            batch = next(iter(val_loader))
        except StopIteration:
            return

        device = pl_module.device
        batch = batch.to(device)

        pl_module.model.eval()
        with torch.no_grad():
            pred_adj = pl_module.model.predict_grn(
                batch, n_samples=self.n_samples
            )

        adj_np = pred_adj.cpu().numpy()
        gene_names = getattr(batch, "gene_names", None)

        # Save heatmap
        try:
            from causaldiffgrn.evaluation.visualize import (
                plot_adjacency_heatmap,
                export_edge_list,
            )
            heatmap_path = self.output_dir / f"adj_heatmap_epoch{epoch:04d}.png"
            plot_adjacency_heatmap(
                adj_np,
                gene_names=gene_names,
                title=f"Predicted GRN — Epoch {epoch}",
                output_path=heatmap_path,
                show_gene_labels=(gene_names is not None and len(gene_names) <= 50),
            )

            edge_path = self.output_dir / f"edges_epoch{epoch:04d}.csv"
            export_edge_list(
                adj_np,
                gene_names=gene_names or [f"gene_{i}" for i in range(adj_np.shape[0])],
                threshold=self.threshold,
                output_path=edge_path,
            )
        except Exception as e:
            logger.warning(f"GRNVisualizationCallback failed at epoch {epoch}: {e}")


class LagrangianLogCallback(pl.Callback):
    """
    Log augmented Lagrangian multiplier values (ρ, α) to the Lightning logger.
    """

    def on_train_epoch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        causal_fn = getattr(pl_module.model, "causal_loss_fn", None)
        if causal_fn is None:
            return
        pl_module.log("causal/rho", causal_fn.rho)
        pl_module.log("causal/alpha", causal_fn.alpha)
        pl_module.log("causal/converged", float(causal_fn.converged))


class CurriculumLogCallback(pl.Callback):
    """
    Log the current training phase (1: supervised only, 2: +diffusion, 3: +causal).
    Useful for monitoring curriculum progress in wandb / tensorboard.
    """

    def on_train_epoch_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        epoch = trainer.current_epoch
        phase1_end = pl_module.phase1_end
        phase3_start = pl_module.phase3_start

        if epoch < phase1_end:
            phase = 1
        elif epoch < phase3_start:
            phase = 2
        else:
            phase = 3

        pl_module.log("curriculum/phase", float(phase))
        pl_module.log("curriculum/epoch", float(epoch))
