"""
train.py — CausalDiffGRN training entry point.

Usage:
    python scripts/train.py --config configs/cigs_human.yaml
    python scripts/train.py --config configs/cigs_human.yaml --resume outputs/run_001/last.ckpt
"""

import argparse
import logging
import os
from pathlib import Path

import yaml
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    LearningRateMonitor,
    RichProgressBar,
)
from pytorch_lightning.loggers import WandbLogger, TensorBoardLogger, CSVLogger

from causaldiffgrn.models.causaldiffgrn import CausalDiffGRN
from causaldiffgrn.training.trainer import CausalDiffGRNTrainer
from causaldiffgrn.data.cigs_dataset import CIGSDataModule

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load a YAML config, resolving _base_ inheritance."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    if "_base_" in cfg:
        base_path = Path(config_path).parent / cfg.pop("_base_")
        base_cfg = load_config(str(base_path))
        base_cfg = _deep_merge(base_cfg, cfg)
        return base_cfg

    return cfg


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base."""
    result = dict(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def build_logger(cfg: dict):
    log_cfg = cfg.get("logging", {})
    logger_name = log_cfg.get("logger", "csv")
    output_dir = cfg.get("experiment", {}).get("output_dir", "outputs/")
    exp_name = cfg.get("experiment", {}).get("name", "run")

    if logger_name == "wandb":
        return WandbLogger(
            project=log_cfg.get("project", "CausalDiffGRN"),
            entity=log_cfg.get("entity", None),
            name=exp_name,
            tags=log_cfg.get("tags", []),
        )
    elif logger_name == "tensorboard":
        return TensorBoardLogger(save_dir=output_dir, name=exp_name)
    else:
        return CSVLogger(save_dir=output_dir, name=exp_name)


def build_callbacks(cfg: dict) -> list:
    train_cfg = cfg.get("training", {})
    output_dir = cfg.get("experiment", {}).get("output_dir", "outputs/")

    callbacks = [
        LearningRateMonitor(logging_interval="epoch"),
        RichProgressBar(),
    ]

    ckpt_cfg = train_cfg.get("checkpoint", {})
    callbacks.append(ModelCheckpoint(
        dirpath=output_dir,
        filename=ckpt_cfg.get("filename", "{epoch:03d}-{val_auprc:.4f}"),
        monitor=ckpt_cfg.get("monitor", "val/auprc"),
        mode=ckpt_cfg.get("mode", "max"),
        save_top_k=cfg.get("experiment", {}).get("save_top_k", 3),
        save_last=True,
    ))

    es_cfg = train_cfg.get("early_stopping", {})
    if es_cfg:
        callbacks.append(EarlyStopping(
            monitor=es_cfg.get("monitor", "val/auprc"),
            patience=es_cfg.get("patience", 20),
            mode=es_cfg.get("mode", "max"),
        ))

    return callbacks


def main():
    parser = argparse.ArgumentParser(description="Train CausalDiffGRN")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--resume", default=None, help="Checkpoint to resume from")
    parser.add_argument("--data_dir", default=None, help="Override data directory")
    parser.add_argument("--output_dir", default=None, help="Override output directory")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    args = parser.parse_args()

    cfg = load_config(args.config)

    # Apply CLI overrides
    if args.data_dir:
        cfg.setdefault("data", {})["data_dir"] = args.data_dir
    if args.output_dir:
        cfg.setdefault("experiment", {})["output_dir"] = args.output_dir
    if args.seed is not None:
        cfg.setdefault("experiment", {})["seed"] = args.seed

    seed = cfg.get("experiment", {}).get("seed", 42)
    pl.seed_everything(seed, workers=True)

    logger.info(f"Config: {cfg.get('experiment', {}).get('name', 'unnamed')}")

    # ── Data module ────────────────────────────────────────────────────────
    data_module = CIGSDataModule(cfg)
    data_module.setup()
    num_genes = data_module.num_genes
    logger.info(f"Dataset: {num_genes} genes")

    # ── Model ──────────────────────────────────────────────────────────────
    model_cfg = cfg.get("model", {})
    model = CausalDiffGRN(
        num_genes=num_genes,
        encoder_cfg=model_cfg.get("encoder", {}),
        diffusion_cfg=model_cfg.get("diffusion", {}),
        causal_cfg=model_cfg.get("causal", {}),
    )

    lit_model = CausalDiffGRNTrainer(model=model, cfg=cfg)

    # ── Trainer ────────────────────────────────────────────────────────────
    train_cfg = cfg.get("training", {})
    pl_logger = build_logger(cfg)
    callbacks = build_callbacks(cfg)

    output_dir = cfg.get("experiment", {}).get("output_dir", "outputs/")
    os.makedirs(output_dir, exist_ok=True)

    trainer = pl.Trainer(
        max_epochs=train_cfg.get("max_epochs", 200),
        precision=train_cfg.get("precision", "32"),
        gradient_clip_val=train_cfg.get("gradient_clip_val", 1.0),
        callbacks=callbacks,
        logger=pl_logger,
        log_every_n_steps=cfg.get("experiment", {}).get("log_every_n_steps", 50),
        deterministic=True,
        accelerator="auto",
        devices="auto",
    )

    # ── Save gene names alongside outputs (needed by infer.py) ────────────
    _sample = data_module.train_dataset[0]
    _gene_names = getattr(_sample, "gene_names", None)
    gene_names_path = None
    if _gene_names is not None:
        gene_names_path = os.path.join(output_dir, "gene_names.txt")
        with open(gene_names_path, "w") as f:
            f.write("\n".join(_gene_names) + "\n")
        logger.info(f"Gene names saved to {gene_names_path} ({len(_gene_names)} genes).")

    logger.info("Starting training...")
    trainer.fit(
        lit_model,
        datamodule=data_module,
        ckpt_path=args.resume,
    )

    best_ckpt = trainer.checkpoint_callback.best_model_path
    logger.info(f"Training complete. Best checkpoint: {best_ckpt}")

    # ── Post-training summary ──────────────────────────────────────────────
    import json as _json
    summary = {
        "experiment": cfg.get("experiment", {}).get("name"),
        "best_checkpoint": best_ckpt,
        "best_val_auprc": float(trainer.checkpoint_callback.best_model_score or 0),
        "total_epochs": trainer.current_epoch,
        "num_genes": num_genes,
        "seed": seed,
        "gene_names_file": gene_names_path,
    }
    summary_path = os.path.join(output_dir, "training_summary.json")
    with open(summary_path, "w") as f:
        _json.dump(summary, f, indent=2)
    logger.info(f"Training summary saved to {summary_path}.")


if __name__ == "__main__":
    main()
