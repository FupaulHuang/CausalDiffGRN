"""
cigs_dataset.py

PyTorch Dataset and PyTorch Lightning DataModule for the CIGS database.

Loads preprocessed graph.pt objects and provides train/val/test DataLoaders
for PyTorch Geometric (single-graph full-batch training).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data
import pytorch_lightning as pl

from causaldiffgrn.data.graph_builder import load_graph

logger = logging.getLogger(__name__)


class CIGSGraphDataset(Dataset):
    """
    Dataset that wraps one or more preprocessed CIGS graph files.

    Each item is a PyG Data object representing one dataset's gene graph,
    split into train/val/test edge subsets based on splits.json.

    Args:
        data_dir:   Directory containing processed graph files.
        split:      One of 'train', 'val', 'test'.
        dataset_ids: Optionally restrict to a subset of dataset IDs.
    """

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        dataset_ids: Optional[list[str]] = None,
    ):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.split = split
        assert split in ("train", "val", "test"), f"Unknown split: {split}"

        # Discover available datasets
        all_datasets = sorted([
            d for d in self.data_dir.iterdir()
            if d.is_dir() and (d / "graph.pt").exists()
        ])

        if dataset_ids is not None:
            all_datasets = [d for d in all_datasets if d.name in dataset_ids]

        if not all_datasets:
            raise FileNotFoundError(
                f"No processed datasets found in {data_dir}. "
                "Run scripts/preprocess.py first."
            )

        self.dataset_dirs = all_datasets
        logger.info(f"Found {len(self.dataset_dirs)} dataset(s) for split='{split}'.")

    def __len__(self) -> int:
        return len(self.dataset_dirs)

    def __getitem__(self, idx: int) -> Data:
        dataset_dir = self.dataset_dirs[idx]

        # Load full graph
        data = load_graph(dataset_dir / "graph.pt")

        # Load edge splits
        splits_path = dataset_dir / "splits.json"
        if not splits_path.exists():
            raise FileNotFoundError(f"splits.json not found in {dataset_dir}.")

        with open(splits_path) as f:
            splits = json.load(f)

        split_info = splits[self.split]

        # Assign split-specific edges to data
        pos_edges = torch.tensor(split_info["pos_edges"], dtype=torch.long)
        neg_edges = torch.tensor(split_info["neg_edges"], dtype=torch.long)

        data.pos_edge_index = pos_edges  # (2, P)
        data.neg_edge_index = neg_edges  # (2, Q)

        return data


class CIGSDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for CIGS graph data.

    Handles train/val/test dataset construction and DataLoader creation.
    Because GRN graphs are processed as single large graphs (full-batch),
    batch_size=1 and the DataLoader simply iterates over datasets.

    Args:
        cfg: Full config dict from YAML.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        data_cfg = cfg.get("data", {})

        self.data_dir = Path(data_cfg.get("data_dir", "data/processed/"))
        self.dataset_id = data_cfg.get("dataset_id", None)
        self.num_workers = data_cfg.get("num_workers", 4)
        self.pin_memory = data_cfg.get("pin_memory", True)
        self.dataset_ids = [self.dataset_id] if self.dataset_id else None

        self._num_genes: int | None = None

        # Datasets (set in setup())
        self.train_dataset: Optional[CIGSGraphDataset] = None
        self.val_dataset: Optional[CIGSGraphDataset] = None
        self.test_dataset: Optional[CIGSGraphDataset] = None

    def setup(self, stage: Optional[str] = None) -> None:
        if stage in ("fit", None):
            self.train_dataset = CIGSGraphDataset(
                self.data_dir, split="train", dataset_ids=self.dataset_ids
            )
            self.val_dataset = CIGSGraphDataset(
                self.data_dir, split="val", dataset_ids=self.dataset_ids
            )
            # Infer num_genes from first sample
            sample = self.train_dataset[0]
            self._num_genes = sample.num_nodes
            logger.info(f"DataModule setup complete. num_genes={self._num_genes}")

        if stage in ("test", None):
            self.test_dataset = CIGSGraphDataset(
                self.data_dir, split="test", dataset_ids=self.dataset_ids
            )

    @property
    def num_genes(self) -> int:
        if self._num_genes is None:
            raise RuntimeError("Call setup() before accessing num_genes.")
        return self._num_genes

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=1,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=_identity_collate,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=_identity_collate,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=_identity_collate,
        )


def _identity_collate(batch: list[Data]) -> Data:
    """
    Collate function that returns a single PyG Data object unchanged.
    Required because PyG Data objects cannot be stacked by the default
    PyTorch collate_fn (and we use full-batch training, batch_size=1).
    """
    assert len(batch) == 1, "CIGSDataModule expects batch_size=1."
    return batch[0]
