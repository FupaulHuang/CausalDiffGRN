# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # 01 — Graph Construction
#
# Walks through the graph construction pipeline step by step:
#   - Building the co-expression kNN graph
#   - Encoding node features (expression, TF flags, chromatin)
#   - Integrating TF–target supervision labels
#   - Visualising the prior graph properties
#   - Saving the processed PyG Data object

# %%
import sys
sys.path.insert(0, "..")

import numpy as np
import torch
import matplotlib.pyplot as plt
import networkx as nx
import scanpy as sc
import yaml
from pathlib import Path

from causaldiffgrn.data.graph_builder import build_graph, save_graph
from causaldiffgrn.data.feature_encoder import build_node_features, compute_spectral_encoding

with open("../configs/cigs_human.yaml") as f:
    cfg = yaml.safe_load(f)

# %% [markdown]
# ## 1. Load preprocessed expression (from notebook 00)

# %%
PROCESSED_DIR = Path("../data/processed/")
dataset_dirs  = [d for d in PROCESSED_DIR.iterdir() if d.is_dir()]

if not dataset_dirs:
    print("No processed datasets. Run: python scripts/preprocess.py --config configs/cigs_human.yaml")
    raise FileNotFoundError

ds_dir = dataset_dirs[0]
print(f"Using dataset: {ds_dir.name}")

adata = sc.read_h5ad(str(ds_dir / "expression.h5ad"))
print(adata)

# %% [markdown]
# ## 2. Build features

# %%
import json, pandas as pd

expr      = adata.X
expression = (expr.toarray() if hasattr(expr, "toarray") else np.array(expr)).T

gene_names = list(adata.var_names)
N = len(gene_names)

# Load TF mask (from metadata)
meta_path = ds_dir / "metadata.json"
tf_mask   = np.zeros(N, dtype=bool)
if (Path("../data/raw/tf_annotations/human_tf_list.tsv")).exists():
    tf_df = pd.read_csv("../data/raw/tf_annotations/human_tf_list.tsv", sep="\t")
    tf_set = set(tf_df.iloc[:,0].tolist())
    tf_mask = np.array([g in tf_set for g in gene_names], dtype=bool)
print(f"TF genes: {tf_mask.sum()} / {N}")

features = build_node_features(expression, tf_mask, gene_names)
print(f"Node feature matrix: {features.shape}")

# %% [markdown]
# ## 3. Build graph with varying kNN k

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

for ax, k in zip(axes, [5, 15, 25]):
    data = build_graph(expression, features, gene_names, tf_mask, knn_k=k)
    degrees = torch.bincount(data.edge_index[0], minlength=N).numpy()
    ax.hist(degrees, bins=25, color="#C678DD", edgecolor="white", alpha=0.85)
    ax.set_title(f"kNN k={k}  |  {data.edge_index.shape[1]} edges")
    ax.set_xlabel("Node degree")
    ax.set_ylabel("Gene count")

plt.suptitle("Co-expression graph degree distribution for different k values", fontweight="bold")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Final graph with TF–target labels

# %%
import json

splits_path = ds_dir / "splits.json"
if splits_path.exists():
    with open(splits_path) as f:
        splits = json.load(f)
    pos_src = np.array(splits["train"]["pos_edges"][0])
    pos_dst = np.array(splits["train"]["pos_edges"][1])
    pos_edges = np.stack([pos_src, pos_dst])
else:
    pos_edges = None
    print("No splits.json found; building graph without supervision labels.")

data = build_graph(
    expression, features, gene_names, tf_mask,
    knn_k=cfg["data"]["graph"]["knn_k"],
    tf_target_pairs=pos_edges,
)
print(data)

# %% [markdown]
# ## 5. Spectral encoding

# %%
ei = data.edge_index.numpy()
spectral_enc = compute_spectral_encoding(ei, num_nodes=N, k=16)
print(f"Spectral encoding: {spectral_enc.shape}")

fig, axes = plt.subplots(1, 4, figsize=(14, 3))
for i, ax in enumerate(axes):
    ax.imshow(spectral_enc[:, i].reshape(-1, 1), aspect="auto", cmap="RdBu_r")
    ax.set_title(f"Eigvec {i+1}")
    ax.axis("off")
plt.suptitle("Laplacian eigenvectors (graph positional encoding)", fontweight="bold")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. Local subgraph around a TF hub

# %%
hub_idx = tf_mask.nonzero()[0][0] if tf_mask.any() else 0
hub_gene = gene_names[hub_idx]

src, dst = data.edge_index.numpy()
neighbor_mask = (src == hub_idx) | (dst == hub_idx)
sub_src = src[neighbor_mask]
sub_dst = dst[neighbor_mask]

G_sub = nx.Graph()
G_sub.add_node(hub_gene, tf=True)
for s, d in zip(sub_src, sub_dst):
    sn, dn = gene_names[s], gene_names[d]
    if sn not in G_sub: G_sub.add_node(sn, tf=bool(tf_mask[s]))
    if dn not in G_sub: G_sub.add_node(dn, tf=bool(tf_mask[d]))
    G_sub.add_edge(sn, dn)

pos = nx.spring_layout(G_sub, seed=0)
colors = ["#E06C75" if G_sub.nodes[n]["tf"] else "#98C379" for n in G_sub.nodes()]

fig, ax = plt.subplots(figsize=(9, 7))
nx.draw_networkx(G_sub, pos=pos, ax=ax, node_color=colors,
                 node_size=400, font_size=6, edge_color="#ABB2BF")
ax.set_title(f"Co-expression neighborhood of TF hub: {hub_gene}", fontweight="bold")
ax.axis("off")
plt.tight_layout()
plt.show()

print(f"Hub gene '{hub_gene}' has {G_sub.number_of_edges()} co-expression neighbors.")
