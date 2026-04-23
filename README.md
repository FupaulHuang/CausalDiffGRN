# CausalDiffGRN

**CausalDiffGRN** is a novel gene regulatory network (GRN) inference framework that integrates Graph Convolution Transformers (GCT), score-based diffusion, and causal structure learning to reconstruct directed, weighted regulatory networks from single-cell and bulk transcriptomic data.

> **Status:** Research prototype — active development. Benchmarking in progress.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Data: CIGS Database](#data-cigs-database)
- [Training](#training)
- [Evaluation](#evaluation)
- [Benchmarks](#benchmarks)
- [Project Structure](#project-structure)
- [Citation](#citation)
- [License](#license)

---

## Overview

Inferring gene regulatory networks (GRNs) from expression data is a core challenge in systems biology. Existing methods such as GENIE3, SCENIC+, and GRNBoost2 rely on tree-based feature importance or correlation-based scoring, which cannot distinguish true regulatory directionality from co-expression artifacts.

CausalDiffGRN addresses three key limitations:

1. **Local vs. global gene interactions** — A Graph Convolution Transformer (GCT) encoder combines neighborhood aggregation (GCN) with long-range attention (Transformer), capturing both local co-regulation and distal TF–target interactions.
2. **Uncertainty in sparse scRNA-seq data** — A score-based diffusion process models the GRN as a generative distribution over adjacency matrices, allowing uncertainty-aware edge sampling.
3. **Correlation vs. causation** — A causal module enforces DAG acyclicity constraints (NOTEARS) and estimates regulatory directionality via Granger causality and ICA-LiNGAM, producing oriented TF → target edges.

Training data is sourced from the **CIGS database** ([https://cigs.iomicscloud.com/](https://cigs.iomicscloud.com/)), which provides curated multi-omics data including scRNA-seq expression matrices, TF binding site annotations, ChIP-seq peaks, and known regulatory relationships.

---

## Architecture

```
CIGS Data
    │
    ▼
Graph Construction ──► Node Features (expression, TF binding, chromatin)
    │
    ▼
┌─────────────────────────────────────┐
│         GCT Encoder                 │
│  GCNConv → GATv2 → TransformerLayer │
│  + Bio-aware positional encoding    │
└──────────────────┬──────────────────┘
                   │
    ┌──────────────▼──────────────┐
    │    Causal Diffusion Module  │
    │  Score-based diffusion      │
    │  + NOTEARS DAG prior        │
    │  + Granger / LiNGAM head    │
    └──────────────┬──────────────┘
                   │
    ┌──────────────▼──────────────┐
    │  Multi-Objective Training   │
    │  Diffusion ELBO             │
    │  + Causal acyclicity loss   │
    │  + TF–target supervision    │
    └──────────────┬──────────────┘
                   │
                   ▼
    Weighted, Directed GRN Adjacency Matrix
```

See [`docs/architecture.md`](docs/architecture.md) for a full technical description of each module.

---

## Installation

### Requirements

- Python ≥ 3.10
- PyTorch ≥ 2.1
- PyTorch Geometric ≥ 2.4
- CUDA 11.8+ (recommended for GPU training)

### Install from source

```bash
git clone https://github.com/<your-org>/CausalDiffGRN.git
cd CausalDiffGRN
pip install -e ".[dev]"
```

### Install dependencies only

```bash
pip install -r requirements.txt
```

---

## Quick Start

### 1. Download CIGS data

```bash
python data/download_cigs.py \
    --organism human \
    --data_types scrna,chipseq,tf_annotations \
    --output_dir data/raw/
```

### 2. Preprocess and build graphs

```bash
python scripts/preprocess.py \
    --config configs/cigs_human.yaml \
    --input data/raw/ \
    --output data/processed/
```

### 3. Train the model

```bash
python scripts/train.py \
    --config configs/cigs_human.yaml \
    --data_dir data/processed/ \
    --output_dir outputs/run_001/
```

### 4. Evaluate

```bash
python scripts/evaluate.py \
    --checkpoint outputs/run_001/best.ckpt \
    --data_dir data/processed/ \
    --output_dir outputs/run_001/eval/
```

### 5. Infer GRN on new data

```bash
python scripts/infer.py \
    --checkpoint outputs/run_001/best.ckpt \
    --expression_matrix my_data/counts.h5ad \
    --output my_data/predicted_grn.csv
```

---

## Data: CIGS Database

CIGS (Cell Identity Gene Signatures) is a multi-omics database accessible at [https://cigs.iomicscloud.com/](https://cigs.iomicscloud.com/). We use the following data types:

| Data type | Usage in CausalDiffGRN |
|---|---|
| scRNA-seq expression matrices | Node features, training expression profiles |
| Bulk RNA-seq | Supplementary expression context |
| TF annotation tables | TF node labeling, supervision |
| ChIP-seq peak files | TF binding site features (edges / node attrs) |
| Known TF–target pairs | Supervised training signal (positive edges) |

See [`docs/cigs_data_guide.md`](docs/cigs_data_guide.md) for detailed instructions on data access, API usage, and preprocessing conventions.

---

## Training

Training uses PyTorch Lightning. Key hyperparameters are managed via YAML configs.

```bash
# Standard training run
python scripts/train.py --config configs/cigs_human.yaml

# Ablation: no causal module
python scripts/train.py --config configs/ablation/no_causal.yaml

# Ablation: no diffusion (discriminative baseline)
python scripts/train.py --config configs/ablation/no_diffusion.yaml
```

See [`docs/architecture.md`](docs/architecture.md) for a full description of the loss function and training curriculum.

---

## Evaluation

Evaluation is performed against gold-standard GRN datasets including:

- **CIGS held-out ChIP-seq** — reserved TF–target pairs not seen during training
- **BEELINE benchmarks** — curated synthetic and real GRN ground truths
- **ENCODE ChIP-seq** — independent experimental validation

```bash
python scripts/evaluate.py \
    --checkpoint <path_to_ckpt> \
    --benchmark beeline \
    --metrics auroc,auprc,causal_acc,f1
```

---

## Benchmarks

> Results to be updated as experiments complete.

| Method | AUROC | AUPRC | Causal Accuracy | Notes |
|---|---|---|---|---|
| GENIE3 | — | — | N/A | Tree-based, undirected |
| GRNBoost2 | — | — | N/A | Gradient boosting |
| SCENIC+ | — | — | N/A | TF motif + GRN |
| DAZZLE | — | — | — | GNN baseline |
| **CausalDiffGRN** | — | — | — | **Ours** |

---

## Project Structure

```
CausalDiffGRN/
├── configs/             # YAML hyperparameter configs
├── data/                # Data download and processing scripts
├── causaldiffgrn/       # Main Python package
│   ├── data/            # Dataset, graph builder, feature encoder
│   ├── models/          # GCT encoder, diffusion, causal module
│   ├── layers/          # Reusable GCN/transformer layers
│   ├── losses/          # Diffusion ELBO, causal, combined losses
│   ├── training/        # Trainer, callbacks, scheduler
│   └── evaluation/      # Metrics, benchmarks, visualization
├── scripts/             # CLI entry points
├── notebooks/           # Exploratory notebooks
├── tests/               # Unit and integration tests
└── docs/                # Extended documentation
```

---

## Citation

If you use CausalDiffGRN in your research, please cite:

```bibtex
@misc{causaldiffgrn2025,
  title   = {CausalDiffGRN: Graph Convolution Transformer with Causal Diffusion for Gene Regulatory Network Inference},
  author  = {Your Name and Collaborators},
  year    = {2025},
  url     = {https://github.com/<your-org>/CausalDiffGRN}
}
```

---

## License

This project is licensed under the MIT License. See [`LICENSE`](LICENSE) for details.
