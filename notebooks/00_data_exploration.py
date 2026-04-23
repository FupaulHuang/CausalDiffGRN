# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # 00 — CIGS Data Exploration
#
# Explores raw CIGS data before preprocessing:
#   - Expression matrix QC metrics
#   - TF annotation coverage in the dataset
#   - ChIP-seq binding site distribution
#   - Co-expression graph topology
#
# **Run after:** `python data/download_cigs.py`
#
# **Convert to .ipynb:** `jupytext --to notebook 00_data_exploration.py`

# %%
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
from pathlib import Path

sc.settings.verbosity = 1
sc.settings.set_figure_params(dpi=100, facecolor="white")

RAW_DIR   = Path("../data/raw/")
SCRNA_DIR = RAW_DIR / "scrna"
TF_DIR    = RAW_DIR / "tf_annotations"

# %% [markdown]
# ## 1. Available datasets

# %%
h5ad_files = sorted(SCRNA_DIR.glob("*.h5ad"))
print(f"Found {len(h5ad_files)} scRNA-seq dataset(s).")
for f in h5ad_files:
    print(f"  {f.name}")

if not h5ad_files:
    raise FileNotFoundError(
        "No .h5ad files found. Run: python data/download_cigs.py"
    )

adata = sc.read_h5ad(str(h5ad_files[0]))
print(f"\nLoaded: {h5ad_files[0].name}")
print(adata)

# %% [markdown]
# ## 2. Quality control

# %%
sc.pp.filter_cells(adata, min_genes=200)
sc.pp.filter_genes(adata, min_cells=3)
adata.var["mt"] = adata.var_names.str.startswith("MT-")
sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True)

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, metric in zip(axes, ["n_genes_by_counts", "total_counts", "pct_counts_mt"]):
    ax.hist(adata.obs[metric], bins=50, color="#61AFEF", edgecolor="white")
    ax.set_xlabel(metric)
    ax.set_ylabel("Cells")
plt.suptitle("QC metrics before filtering", fontweight="bold")
plt.tight_layout()
plt.show()

print(f"Cells before MT filter : {adata.n_obs}")
adata = adata[adata.obs.pct_counts_mt < 5].copy()
print(f"Cells after MT filter  : {adata.n_obs}")

# %% [markdown]
# ## 3. Normalization and HVG selection

# %%
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=3000, flavor="seurat_v3")
print(f"HVGs selected: {adata.var.highly_variable.sum()}")

# %% [markdown]
# ## 4. UMAP (sanity check)

# %%
sc.pp.scale(adata, max_value=10)
sc.tl.pca(adata, n_comps=50)
sc.pp.neighbors(adata, n_pcs=30)
sc.tl.umap(adata)
sc.tl.leiden(adata, resolution=0.5)
sc.pl.umap(adata, color=["leiden"], title="Leiden clusters", show=True)

# %% [markdown]
# ## 5. TF coverage in HVG set

# %%
tf_path = TF_DIR / "human_tf_list.tsv"
if tf_path.exists():
    tf_df  = pd.read_csv(tf_path, sep="\t")
    tf_set = set(tf_df.iloc[:, 0].tolist())
    hvg_set = set(adata.var_names[adata.var.highly_variable])
    tf_in_hvg = tf_set & hvg_set
    print(f"TFs in annotation : {len(tf_set)}")
    print(f"TFs in HVG set    : {len(tf_in_hvg)}")
    print(f"Coverage          : {len(tf_in_hvg)/len(hvg_set)*100:.1f}%")
else:
    print("TF list not found — run download_cigs.py with --data_types tf_annotations")

# %% [markdown]
# ## 6. Co-expression graph properties

# %%
import sys; sys.path.insert(0, "..")
from causaldiffgrn.data.graph_builder import build_graph
from causaldiffgrn.data.feature_encoder import build_node_features

adata_hvg   = adata[:, adata.var.highly_variable].copy()
expr        = adata_hvg.X
expression  = (expr.toarray() if hasattr(expr, "toarray") else np.array(expr)).T  # (genes, cells)
gene_names  = list(adata_hvg.var_names)
tf_mask     = np.array([g in tf_set for g in gene_names], dtype=bool) if tf_path.exists() else np.zeros(len(gene_names), dtype=bool)
features    = build_node_features(expression, tf_mask, gene_names)
data        = build_graph(expression, features, gene_names, tf_mask, knn_k=15)

import torch
degrees = torch.bincount(data.edge_index[0], minlength=data.num_nodes).numpy()
print(f"Graph: {data.num_nodes} nodes | {data.edge_index.shape[1]} edges | mean degree {degrees.mean():.1f}")

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(degrees, bins=30, color="#C678DD", edgecolor="white")
ax.set_xlabel("Node degree")
ax.set_ylabel("Gene count")
ax.set_title("Co-expression kNN graph: degree distribution")
plt.tight_layout()
plt.show()
