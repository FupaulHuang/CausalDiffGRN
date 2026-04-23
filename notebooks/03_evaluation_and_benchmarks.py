# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # 03 — Evaluation and Benchmarks
#
# Evaluates a trained CausalDiffGRN checkpoint and compares against
# GENIE3 and correlation baselines on the same CIGS holdout test set.
#
# **Run after:** `python scripts/train.py --config configs/cigs_human.yaml`

# %%
import sys
sys.path.insert(0, "..")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import yaml

from causaldiffgrn.training.trainer import CausalDiffGRNTrainer
from causaldiffgrn.data.cigs_dataset import CIGSDataModule
from causaldiffgrn.evaluation.metrics import evaluate_grn
from causaldiffgrn.evaluation.benchmarks import benchmark_all_baselines
from causaldiffgrn.evaluation.visualize import plot_auroc_auprc_curves

# TODO: set path to your best checkpoint
CKPT_PATH = "../outputs/run_001/best.ckpt"
DATA_DIR  = "../data/processed/"

# %% [markdown]
# ## 1. Load model

# %%
try:
    lit_model = CausalDiffGRNTrainer.load_from_checkpoint(CKPT_PATH)
    model = lit_model.model
    cfg   = lit_model.cfg
    print("Checkpoint loaded successfully.")
except FileNotFoundError:
    print(f"Checkpoint not found: {CKPT_PATH}")
    print("Run scripts/train.py first, then update CKPT_PATH.")
    raise

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
model.eval()
print(f"Using device: {device}")

# %% [markdown]
# ## 2. Load test data

# %%
cfg["data"]["data_dir"] = DATA_DIR
data_module = CIGSDataModule(cfg)
data_module.setup(stage="test")

test_loader = data_module.test_dataloader()
batch = next(iter(test_loader))
batch = batch.to(device)

print(f"Test graph: {batch.num_nodes} genes")
print(f"Positive test edges: {batch.pos_edge_index.shape[1]}")
print(f"Negative test edges: {batch.neg_edge_index.shape[1]}")

# %% [markdown]
# ## 3. CausalDiffGRN predictions

# %%
with torch.no_grad():
    pred_adj = model.predict_grn(batch, n_samples=20)

adj_np  = pred_adj.cpu().numpy()
pos_ei  = batch.pos_edge_index.cpu().numpy()
neg_ei  = batch.neg_edge_index.cpu().numpy()

metrics_causaldiffgrn = evaluate_grn(adj_np, pos_ei, neg_ei)
print("=== CausalDiffGRN ===")
print(metrics_causaldiffgrn)

# %% [markdown]
# ## 4. Baseline comparisons

# %%
# Get expression matrix for baselines
expr_np = batch.x[:, :2].cpu().numpy()  # use expr_mean and expr_std columns
# TODO: for proper baseline comparison, use the full expression matrix
# stored in data/processed/<id>/expression.h5ad

tf_mask    = batch.tf_mask.cpu().numpy()
gene_names = getattr(batch, "gene_names", [f"gene_{i}" for i in range(batch.num_nodes)])

baseline_results = benchmark_all_baselines(
    expression=expr_np.T,     # (cells, genes) → (genes, cells) handled inside
    tf_mask=tf_mask,
    gene_names=gene_names,
    true_pos_edges=pos_ei,
    true_neg_edges=neg_ei,
    run_genie3_flag=True,
    run_grnboost2_flag=False,
)

# %% [markdown]
# ## 5. Summary table

# %%
all_results = {"CausalDiffGRN": metrics_causaldiffgrn, **baseline_results}

rows = []
for name, m in all_results.items():
    rows.append({
        "Method":  name,
        "AUROC":   f"{m.auroc:.4f}",
        "AUPRC":   f"{m.auprc:.4f}",
        "EP@50":   f"{m.early_precision_50:.4f}",
        "EP@100":  f"{m.early_precision_100:.4f}",
        "F1":      f"{m.f1:.4f}",
    })

summary_df = pd.DataFrame(rows)
print(summary_df.to_string(index=False))

# %% [markdown]
# ## 6. ROC and PR curves

# %%
# Build score/label arrays for curve plotting
src_p, dst_p = pos_ei
src_n, dst_n = neg_ei

scores = np.concatenate([adj_np[src_p, dst_p], adj_np[src_n, dst_n]])
labels = np.concatenate([np.ones(len(src_p)), np.zeros(len(src_n))])

fig = plot_auroc_auprc_curves(
    pred_scores=scores,
    true_labels=labels,
    model_name="CausalDiffGRN",
    output_path="../outputs/eval_curves.png",
)
plt.show()

# %% [markdown]
# ## 7. Bar chart comparison

# %%
methods = [r["Method"] for r in rows]
aurocs  = [float(r["AUROC"]) for r in rows]
auprcs  = [float(r["AUPRC"]) for r in rows]

x    = np.arange(len(methods))
w    = 0.35
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(x - w/2, aurocs, w, label="AUROC", color="#E06C75", alpha=0.85)
ax.bar(x + w/2, auprcs, w, label="AUPRC", color="#61AFEF", alpha=0.85)

ax.set_xticks(x)
ax.set_xticklabels(methods, rotation=20, ha="right")
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score")
ax.set_title("GRN inference benchmark comparison")
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()
