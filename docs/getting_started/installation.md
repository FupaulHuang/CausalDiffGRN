# Installation

## Requirements

| Requirement | Minimum version | Notes |
|---|---|---|
| Python | 3.10 | 3.11 or 3.12 recommended |
| PyTorch | 2.1.0 | CPU-only supported; CUDA 11.8+ for GPU |
| PyTorch Geometric | 2.4.0 | Requires matching `torch-scatter`, `torch-sparse` |
| CUDA (optional) | 11.8 | Required for GPU training |

---

## Recommended: install from source

```bash
git clone https://github.com/<your-org>/CausalDiffGRN.git
cd CausalDiffGRN
```

### GPU (CUDA 11.8)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
pip install torch-geometric
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.1.0+cu118.html
pip install -e ".[dev]"
```

### GPU (CUDA 12.1)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install torch-geometric
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.1.0+cu121.html
pip install -e ".[dev]"
```

### CPU only

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install torch-geometric
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.1.0+cpu.html
pip install -e ".[dev]"
```

---

## Verify installation

```python
import causaldiffgrn
print(causaldiffgrn.__version__)   # should print "0.1.0"

import torch
import torch_geometric
print(torch.__version__)
print(torch_geometric.__version__)
```

---

## Pre-commit hooks (for contributors)

```bash
pip install pre-commit
pre-commit install
```

This sets up automatic linting (ruff) and formatting checks on every commit.

---

## Optional dependencies

| Package | Purpose | Install |
|---|---|---|
| `lingam` | ICA-LiNGAM causal discovery | `pip install lingam` |
| `arboreto` | GRNBoost2 baseline | `pip install arboreto` |
| `statsmodels` | Granger causality | `pip install statsmodels` |
| `pybedtools` | ChIP-seq BED processing | `pip install pybedtools` |
| `pyvis` | Interactive GRN visualization | `pip install pyvis` |
| `wandb` | Experiment tracking | `pip install wandb` |

---

## Troubleshooting

**`torch-scatter` / `torch-sparse` install fails**

These packages require matching PyTorch and CUDA versions. Use the
[PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/notes/installation.html)
to find the correct wheel URL for your setup.

**`lingam` import error**

LiNGAM is optional. If not installed, `estimate_causal_order_lingam()` logs a
warning and returns `None`, and the model trains without the LiNGAM prior.
Set `use_lingam_init: false` in your config to suppress the warning.

**CUDA out of memory**

Reduce `max_genes` in your config (e.g., from 3000 to 1500), or set
`precision: "16-mixed"` in `training`. The Transformer attention is
$O(N^2)$ in memory — halving $N$ quarters the attention memory.
