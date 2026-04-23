"""
conftest.py

Shared pytest fixtures and configuration for the CausalDiffGRN test suite.

Fixtures defined here are automatically available to all test files.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch_geometric.data import Data


# ── Configuration ─────────────────────────────────────────────────────────────

# Deterministic tests
torch.manual_seed(0)
np.random.seed(0)


# ── Size constants (kept small for fast unit tests) ───────────────────────────

NUM_GENES = 12
NUM_CELLS = 40
INPUT_DIM = 196
EMB_DIM   = 64
HIDDEN_DIM = 64


# ── Expression and graph fixtures ─────────────────────────────────────────────

@pytest.fixture(scope="session")
def rng():
    return np.random.default_rng(42)


@pytest.fixture(scope="session")
def synthetic_expression(rng):
    """(NUM_GENES, NUM_CELLS) log-normalized expression matrix."""
    return rng.exponential(scale=1.5, size=(NUM_GENES, NUM_CELLS)).astype(np.float32)


@pytest.fixture(scope="session")
def gene_names():
    return [f"GENE{i:04d}" for i in range(NUM_GENES)]


@pytest.fixture(scope="session")
def tf_mask():
    """3 TF genes among NUM_GENES total."""
    mask = np.zeros(NUM_GENES, dtype=bool)
    mask[[0, 4, 9]] = True
    return mask


@pytest.fixture
def pyg_data():
    """
    Minimal PyG Data object for NUM_GENES genes.

    Uses a ring graph as the prior co-expression graph.
    Includes pos_edge_index and neg_edge_index for supervised training.
    """
    torch.manual_seed(42)
    x = torch.randn(NUM_GENES, INPUT_DIM)

    # Ring graph (undirected)
    src = torch.arange(NUM_GENES)
    dst = (torch.arange(NUM_GENES) + 1) % NUM_GENES
    edge_index = torch.stack([
        torch.cat([src, dst]),
        torch.cat([dst, src]),
    ])

    # Positive and negative edges
    pos_src = torch.tensor([0, 4, 9])
    pos_dst = torch.tensor([1, 5, 10])
    neg_src = torch.tensor([2, 6, 11])
    neg_dst = torch.tensor([7, 3, 8])

    tf_mask_t = torch.zeros(NUM_GENES, dtype=torch.bool)
    tf_mask_t[[0, 4, 9]] = True

    return Data(
        x=x,
        edge_index=edge_index,
        pos_edge_index=torch.stack([pos_src, pos_dst]),
        neg_edge_index=torch.stack([neg_src, neg_dst]),
        tf_mask=tf_mask_t,
        gene_names=[f"GENE{i:04d}" for i in range(NUM_GENES)],
        num_nodes=NUM_GENES,
    )


@pytest.fixture
def minimal_cfg():
    """Minimal config dict for testing trainers and data modules."""
    return {
        "experiment": {
            "name": "test_run",
            "seed": 42,
            "output_dir": "/tmp/causaldiffgrn_test/",
            "save_top_k": 1,
            "log_every_n_steps": 1,
        },
        "data": {
            "organism": "human",
            "data_dir": "data/processed/",
            "num_workers": 0,
            "pin_memory": False,
            "graph": {"knn_k": 5, "knn_metric": "cosine", "min_expression": 0.0, "max_genes": 100},
            "features": {
                "pathway_embedding_dim": 64,
                "gene_embedding_dim": 128,
                "spectral_k": 16,
            },
            "splits": {"train_frac": 0.8, "val_frac": 0.1, "test_frac": 0.1, "neg_pos_ratio": 3},
        },
        "model": {
            "encoder": {
                "input_dim": INPUT_DIM,
                "hidden_dim": HIDDEN_DIM,
                "output_dim": EMB_DIM,
                "num_gat_layers": 2,
                "gat_heads": 4,
                "num_transformer_layers": 1,
                "transformer_nhead": 4,
                "transformer_ffn_dim": 64,
                "dropout": 0.0,
            },
            "diffusion": {
                "T": 5,
                "noise_schedule": "cosine",
                "hidden_dim": 32,
                "num_layers": 2,
                "cross_attention_heads": 4,
            },
            "causal": {
                "rho_init": 1.0,
                "alpha_init": 0.0,
                "rho_max": 100.0,
                "update_interval": 2,
                "h_tolerance": 1e-4,
            },
        },
        "training": {
            "max_epochs": 3,
            "batch_size": 1,
            "gradient_clip_val": 1.0,
            "precision": "32",
            "optimizer": {"name": "adamw", "lr": 1e-3, "weight_decay": 0.0, "betas": [0.9, 0.999]},
            "scheduler": {"name": "cosine_with_warmup", "warmup_epochs": 1, "min_lr": 1e-6},
            "loss": {"lambda_diffusion": 1.0, "lambda_causal": 0.5, "lambda_supervised": 1.0},
            "curriculum": {"phase1_end": 1, "phase2_end": 2, "phase3_start": 3},
            "early_stopping": {"monitor": "val/auprc", "patience": 10, "mode": "max"},
            "checkpoint": {"monitor": "val/auprc", "mode": "max"},
        },
        "evaluation": {
            "metrics": ["auroc", "auprc"],
            "threshold": "optimal",
            "n_diffusion_samples": 2,
        },
        "logging": {
            "logger": "csv",
            "project": "CausalDiffGRN",
        },
    }
