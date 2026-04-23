# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # 04 — Case Study: TF Target Identification
#
# Demonstrates how to use CausalDiffGRN predictions to:
#   - Identify top predicted targets of a specific TF (e.g., TP53, MYC)
#   - Compare predicted directionality with known ChIP-seq evidence
#   - Visualize the local regulatory subnetwork around a TF of interest
#   - Investigate novel predicted edges not in known databases

# %%
import sys
sys.path.insert(0, "..")

import numpy as np
import pandas as pd
import torch
import networkx as nx
import matplotlib.pyplot as plt
from pathlib import Path

from causaldiffgrn.training.trainer import CausalDiffGRNTrainer
from causaldiffgrn.data.cigs_dataset import CIGSDataModule
from causaldiffgrn.evaluation.visualize import export_edge_list

CKPT_PATH = "../outputs/run_001/best.ckpt"
DATA_DIR  = "../data/processed/"
TF_OF_INTEREST = "TP53"    # Change to any TF in your dataset

# %% [markdown]
# ## 1. Load model and predict GRN

# %%
try:
    lit_model = CausalDiffGRNTrainer.load_from_checkpoint(CKPT_PATH)
except FileNotFoundError:
    print(f"Checkpoint not found: {CKPT_PATH}. Run scripts/train.py first.")
    raise

model = lit_model.model
cfg   = lit_model.cfg
cfg["data"]["data_dir"] = DATA_DIR

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = model.to(device)
model.eval()

data_module = CIGSDataModule(cfg)
data_module.setup(stage="test")
batch = next(iter(data_module.test_dataloader())).to(device)

with torch.no_grad():
    pred_adj = model.predict_grn(batch, n_samples=20)

adj_np     = pred_adj.cpu().numpy()
gene_names = getattr(batch, "gene_names", [f"gene_{i}" for i in range(batch.num_nodes)])
tf_mask    = batch.tf_mask.cpu().numpy()
gene_to_idx = {g: i for i, g in enumerate(gene_names)}

print(f"Predicted GRN: {batch.num_nodes} genes, {(adj_np > 0.5).sum()} edges (threshold=0.5)")

# %% [markdown]
# ## 2. Export full edge list

# %%
edge_df = export_edge_list(
    adj_np,
    gene_names=gene_names,
    threshold=0.3,
    output_path="../outputs/predicted_grn_full.csv",
    tf_mask=tf_mask,
)
print(f"Total edges above 0.3 threshold: {len(edge_df)}")
edge_df.head(10)

# %% [markdown]
# ## 3. TF of interest: top predicted targets

# %%
if TF_OF_INTEREST not in gene_to_idx:
    available_tfs = [g for g, i in gene_to_idx.items() if tf_mask[i]]
    print(f"{TF_OF_INTEREST} not in dataset. Available TFs (first 20): {available_tfs[:20]}")
    TF_OF_INTEREST = available_tfs[0] if available_tfs else None

if TF_OF_INTEREST:
    tf_idx = gene_to_idx[TF_OF_INTEREST]
    tf_row = adj_np[tf_idx, :]   # predicted weights from this TF to all targets

    # Rank targets by predicted weight
    target_order = np.argsort(tf_row)[::-1]
    top_targets = [
        {"rank": r+1, "target": gene_names[j], "weight": tf_row[j]}
        for r, j in enumerate(target_order[:20])
        if j != tf_idx
    ]

    top_df = pd.DataFrame(top_targets)
    print(f"\nTop 20 predicted targets of {TF_OF_INTEREST}:")
    print(top_df.to_string(index=False))

# %% [markdown]
# ## 4. Compare with known ChIP-seq targets

# %%
tf_target_path = Path(f"../data/raw/tf_annotations/human_tf_target_pairs.tsv")
known_set = set()
if tf_target_path.exists() and TF_OF_INTEREST:
    pairs_df = pd.read_csv(tf_target_path, sep="\t")
    tf_col = pairs_df.columns[0]
    tgt_col = pairs_df.columns[1]
    known_set = set(
        pairs_df[pairs_df[tf_col] == TF_OF_INTEREST][tgt_col].tolist()
    )
    print(f"Known ChIP-seq targets of {TF_OF_INTEREST}: {len(known_set)}")

    if top_targets:
        for row in top_targets[:20]:
            row["known_chipseq"] = "✓" if row["target"] in known_set else ""
        top_df_annotated = pd.DataFrame(top_targets)
        print(f"\nAnnotated top-20 predictions:")
        print(top_df_annotated.to_string(index=False))

        novel = [r["target"] for r in top_targets if not r["known_chipseq"]]
        print(f"\nNovel predicted targets (not in ChIP-seq): {novel[:10]}")

# %% [markdown]
# ## 5. Subnetwork visualization

# %%
if TF_OF_INTEREST:
    THRESHOLD = 0.5
    MAX_TARGETS = 30

    tf_idx_val = gene_to_idx[TF_OF_INTEREST]
    targets = [
        (gene_names[j], adj_np[tf_idx_val, j])
        for j in range(len(gene_names))
        if j != tf_idx_val and adj_np[tf_idx_val, j] >= THRESHOLD
    ]
    targets.sort(key=lambda x: x[1], reverse=True)
    targets = targets[:MAX_TARGETS]

    G = nx.DiGraph()
    G.add_node(TF_OF_INTEREST, node_type="tf")
    for tgt_name, weight in targets:
        G.add_node(tgt_name, node_type="known" if tgt_name in known_set else "novel")
        G.add_edge(TF_OF_INTEREST, tgt_name, weight=weight)

    pos    = nx.spring_layout(G, seed=42)
    colors = ["#E06C75" if G.nodes[n]["node_type"] == "tf"
              else "#98C379" if G.nodes[n]["node_type"] == "known"
              else "#61AFEF"
              for n in G.nodes()]
    widths = [G[u][v]["weight"] * 2 for u, v in G.edges()]

    fig, ax = plt.subplots(figsize=(12, 8))
    nx.draw_networkx(
        G, pos=pos, ax=ax,
        node_color=colors, node_size=600,
        edge_color="#ABB2BF", width=widths,
        font_size=7, arrows=True, arrowsize=12,
    )
    from matplotlib.patches import Patch
    legend = [
        Patch(color="#E06C75", label=f"TF ({TF_OF_INTEREST})"),
        Patch(color="#98C379", label="Known ChIP-seq target"),
        Patch(color="#61AFEF", label="Novel predicted target"),
    ]
    ax.legend(handles=legend, loc="upper left", fontsize=9)
    ax.set_title(
        f"{TF_OF_INTEREST} regulatory subnetwork\n"
        f"(threshold={THRESHOLD}, top {len(targets)} targets)",
        fontweight="bold",
    )
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(f"../outputs/{TF_OF_INTEREST}_subnetwork.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Subnetwork: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
