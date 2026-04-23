# Quick Start

This guide walks from a fresh install to a trained model and evaluated GRN
in five steps. Estimated time: ~30 minutes setup + training time.

---

## Step 0: Prerequisites

```bash
git clone https://github.com/<your-org>/CausalDiffGRN.git
cd CausalDiffGRN
pip install -e ".[dev]"
```

Set your CIGS API key:

```bash
export CIGS_API_KEY="your_api_key_here"
```

Register at [https://cigs.iomicscloud.com/](https://cigs.iomicscloud.com/) to obtain a key.

---

## Step 1: Download data

```bash
python data/download_cigs.py \
    --organism human \
    --data_types scrna,chipseq,tf_annotations \
    --output_dir data/raw/
```

Expected output:

```
data/raw/
├── scrna/            ← .h5ad expression files
├── chipseq/          ← .bed TF binding files
└── tf_annotations/   ← TF list + TF–target pairs TSV
```

See [CIGS Data Guide](../cigs_data_guide.md) for details on each data type.

---

## Step 2: Preprocess

```bash
python scripts/preprocess.py \
    --config configs/cigs_human.yaml \
    --input  data/raw/ \
    --output data/processed/ \
    --seed   42
```

This script:
- Filters low-quality cells (MT% > 5%)
- Normalizes and selects 3,000 highly variable genes
- Builds the co-expression kNN graph ($k=20$)
- Encodes node features (expression, TF flags, chromatin, pathway embeddings)
- Creates train/val/test edge splits (80/10/10)

Output per dataset:

```
data/processed/<dataset_id>/
├── graph.pt        ← PyG Data object (the main input to the model)
├── expression.h5ad ← normalized AnnData
├── splits.json     ← train/val/test edge splits
└── metadata.json   ← dataset statistics
```

---

## Step 3: Train

```bash
python scripts/train.py \
    --config configs/cigs_human.yaml \
    --output_dir outputs/run_001/
```

**Training phases** (controlled by `training.curriculum` in the config):

| Phase | Epochs | Active losses |
|---|---|---|
| 1: Warm-up | 1–10 | Supervised TF–target BCE only |
| 2: +Diffusion | 11–30 | + Diffusion denoising score matching |
| 3: +Causal | 31+ | + NOTEARS acyclicity penalty |

**Monitor training** with WandB (set `logging.logger: wandb`) or TensorBoard
(`logging.logger: tensorboard`).

**Resume a run:**

```bash
python scripts/train.py \
    --config configs/cigs_human.yaml \
    --resume outputs/run_001/last.ckpt
```

**Ablation studies:**

```bash
# No causal module
python scripts/train.py --config configs/ablation/no_causal.yaml

# No diffusion (discriminative only)
python scripts/train.py --config configs/ablation/no_diffusion.yaml
```

---

## Step 4: Evaluate

```bash
python scripts/evaluate.py \
    --checkpoint outputs/run_001/best.ckpt \
    --data_dir   data/processed/ \
    --output_dir outputs/run_001/eval/ \
    --benchmark  cigs_holdout,beeline \
    --n_samples  20
```

Output:

```
outputs/run_001/eval/
├── results.json           ← full metrics per dataset
├── results_summary.csv    ← comparison table
└── eval_curves.png        ← ROC + PR curves (if generated)
```

---

## Step 5: Infer GRN on new data

```bash
python scripts/infer.py \
    --checkpoint  outputs/run_001/best.ckpt \
    --expression  my_data/counts.h5ad \
    --output      my_data/predicted_grn.csv \
    --threshold   0.5 \
    --n_samples   20 \
    --tf_source_only
```

The output CSV has columns: `rank`, `source_gene`, `target_gene`, `weight`, `is_tf_source`.

---

## Programmatic usage

```python
import torch
from causaldiffgrn import CausalDiffGRN
from causaldiffgrn.training.trainer import CausalDiffGRNTrainer
from causaldiffgrn.data.graph_builder import load_graph

# Load a trained model
lit = CausalDiffGRNTrainer.load_from_checkpoint("outputs/run_001/best.ckpt")
model = lit.model.eval()

# Load a processed graph
data = load_graph("data/processed/my_dataset/graph.pt")

# Predict GRN
with torch.no_grad():
    adj = model.predict_grn(data, n_samples=20)  # (N, N) tensor

print(f"Predicted adjacency: {adj.shape}, max weight: {adj.max():.3f}")
```

---

## Notebooks

Five annotated notebooks walk through each step interactively:

| Notebook | Contents |
|---|---|
| `notebooks/00_data_exploration.py` | QC, normalization, TF coverage |
| `notebooks/01_graph_construction.py` | kNN graph, features, spectral encoding |
| `notebooks/02_model_training.py` | Training loop, loss curves, visual outputs |
| `notebooks/03_evaluation_and_benchmarks.py` | AUROC/AUPRC, baseline comparison |
| `notebooks/04_case_study_tf_targets.py` | TF subnetwork, novel edge discovery |

Convert to `.ipynb` with [jupytext](https://jupytext.readthedocs.io/):

```bash
pip install jupytext
jupytext --to notebook notebooks/00_data_exploration.py
```
