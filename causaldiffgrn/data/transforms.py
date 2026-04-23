"""
transforms.py

Graph augmentation and normalization transforms for CausalDiffGRN training.

Applied during the training DataLoader to improve model robustness:
  - DropEdge       — randomly drop a fraction of co-expression edges
  - FeatureMask    — randomly zero out node feature dimensions
  - GaussianNoise  — add Gaussian noise to continuous node features
  - NegEdgeResample — resample negative edges each epoch (avoids memorisation)

All transforms operate on PyG Data objects and are composable.
"""

from __future__ import annotations

import torch
from torch_geometric.data import Data
from torch_geometric.transforms import BaseTransform


class DropEdge(BaseTransform):
    """
    Randomly drop a fraction of edges from the prior co-expression graph.

    Helps prevent the GCT encoder from over-relying on potentially noisy
    co-expression edges, forcing it to learn more robust representations.

    Args:
        p: Probability of dropping each edge (default 0.1).
    """

    def __init__(self, p: float = 0.1):
        if not 0.0 <= p < 1.0:
            raise ValueError(f"Drop probability must be in [0, 1), got {p}.")
        self.p = p

    def __call__(self, data: Data) -> Data:
        edge_index = data.edge_index
        num_edges = edge_index.shape[1]

        keep_mask = torch.rand(num_edges) >= self.p
        data.edge_index = edge_index[:, keep_mask]

        if hasattr(data, "edge_attr") and data.edge_attr is not None:
            data.edge_attr = data.edge_attr[keep_mask]

        return data

    def __repr__(self) -> str:
        return f"DropEdge(p={self.p})"


class FeatureMask(BaseTransform):
    """
    Randomly zero out individual node feature dimensions during training.

    Analogous to feature dropout, this prevents over-reliance on any
    single feature type (e.g., chromatin accessibility for all genes).

    Args:
        p:             Probability of masking each feature dimension.
        protect_cols:  Column indices to never mask (e.g., TF flag at col 2).
    """

    def __init__(self, p: float = 0.1, protect_cols: list[int] | None = None):
        self.p = p
        self.protect_cols = protect_cols or []

    def __call__(self, data: Data) -> Data:
        if data.x is None:
            return data

        x = data.x.clone()
        N, K = x.shape

        mask = torch.rand(K) < self.p
        for col in self.protect_cols:
            mask[col] = False

        x[:, mask] = 0.0
        data.x = x
        return data

    def __repr__(self) -> str:
        return f"FeatureMask(p={self.p}, protect_cols={self.protect_cols})"


class GaussianNoise(BaseTransform):
    """
    Add Gaussian noise to continuous node feature columns.

    Only applied to specified feature columns (default: expression
    mean and std at columns 0 and 1). Categorical features (TF flag)
    and embedding columns are excluded by default.

    Args:
        sigma:         Standard deviation of the Gaussian noise.
        feature_cols:  Column indices to apply noise to.
                       If None, applies to all columns except TF flag (col 2).
    """

    def __init__(self, sigma: float = 0.05, feature_cols: list[int] | None = None):
        self.sigma = sigma
        self.feature_cols = feature_cols  # None = all except TF flag

    def __call__(self, data: Data) -> Data:
        if data.x is None:
            return data

        x = data.x.clone()
        K = x.shape[1]

        if self.feature_cols is not None:
            cols = torch.tensor(self.feature_cols, dtype=torch.long)
        else:
            # Default: apply noise to expression cols (0, 1) and chromatin (3)
            cols = torch.tensor([0, 1, 3], dtype=torch.long)
            cols = cols[cols < K]

        if len(cols) > 0:
            noise = torch.randn(x.shape[0], len(cols)) * self.sigma
            x[:, cols] = x[:, cols] + noise

        data.x = x
        return data

    def __repr__(self) -> str:
        return f"GaussianNoise(sigma={self.sigma})"


class NegEdgeResample(BaseTransform):
    """
    Resample negative edges on-the-fly each training step.

    This prevents the model from memorising a fixed set of negative
    edges and improves calibration. Sampled edges are guaranteed to
    not overlap with known positive pairs.

    Args:
        neg_pos_ratio:  Number of negative edges per positive edge.
        seed:           Optional fixed seed (set to None for true randomness).
    """

    def __init__(self, neg_pos_ratio: int = 5, seed: int | None = None):
        self.neg_pos_ratio = neg_pos_ratio
        self._rng = torch.Generator()
        if seed is not None:
            self._rng.manual_seed(seed)

    def __call__(self, data: Data) -> Data:
        if not hasattr(data, "pos_edge_index"):
            return data

        N = data.num_nodes
        pos_ei = data.pos_edge_index
        num_pos = pos_ei.shape[1]
        num_neg_needed = num_pos * self.neg_pos_ratio

        # Build positive edge set for fast lookup
        pos_set = set(
            zip(pos_ei[0].tolist(), pos_ei[1].tolist())
        )

        neg_src, neg_dst = [], []
        attempts = 0
        max_attempts = num_neg_needed * 20

        while len(neg_src) < num_neg_needed and attempts < max_attempts:
            i = torch.randint(0, N, (1,), generator=self._rng).item()
            j = torch.randint(0, N, (1,), generator=self._rng).item()
            if i != j and (i, j) not in pos_set:
                neg_src.append(i)
                neg_dst.append(j)
            attempts += 1

        if neg_src:
            data.neg_edge_index = torch.tensor(
                [neg_src, neg_dst], dtype=torch.long
            )

        return data

    def __repr__(self) -> str:
        return f"NegEdgeResample(neg_pos_ratio={self.neg_pos_ratio})"


class Compose:
    """
    Compose a list of transforms, applying them sequentially.

    Compatible with PyG Data objects. Equivalent to
    torch_geometric.transforms.Compose but supports any callable.
    """

    def __init__(self, transforms: list):
        self.transforms = transforms

    def __call__(self, data: Data) -> Data:
        for t in self.transforms:
            data = t(data)
        return data

    def __repr__(self) -> str:
        parts = "\n  ".join(repr(t) for t in self.transforms)
        return f"Compose([\n  {parts}\n])"


def get_train_transforms(cfg: dict) -> Compose:
    """
    Build the standard training transform pipeline from config.

    Uses cfg['data']['augmentation'] sub-dict if present.

    Returns a Compose of augmentation transforms.
    """
    aug_cfg = cfg.get("data", {}).get("augmentation", {})

    transforms = []

    if aug_cfg.get("drop_edge", True):
        p = aug_cfg.get("drop_edge_p", 0.1)
        transforms.append(DropEdge(p=p))

    if aug_cfg.get("feature_mask", True):
        p = aug_cfg.get("feature_mask_p", 0.1)
        transforms.append(FeatureMask(p=p, protect_cols=[2]))  # protect TF flag

    if aug_cfg.get("gaussian_noise", True):
        sigma = aug_cfg.get("gaussian_noise_sigma", 0.05)
        transforms.append(GaussianNoise(sigma=sigma))

    if aug_cfg.get("neg_resample", True):
        ratio = cfg.get("data", {}).get("splits", {}).get("neg_pos_ratio", 5)
        transforms.append(NegEdgeResample(neg_pos_ratio=ratio))

    return Compose(transforms)
