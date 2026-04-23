# ---
# jupyter:
#   jupytext:
#     formats: py:percent
# ---

# %% [markdown]
# # 02 — Model Training
#
# Demonstrates end-to-end training of CausalDiffGRN:
#   1. Load preprocessed CIGS graph data
#   2. Instantiate the model from config
#   3. Run a short training loop and inspect loss curves
#   4. Visualize intermediate GRN predictions
#
# **Run after:** `python scripts/preprocess.py --config configs/cigs_human.yaml`

# %%
import sys
sys.path.insert(0, "..")

import yaml
import torch
import pytorch_lightning as pl
import matplotlib.pyplot as plt
from pathlib import Path

from causaldiffgrn.models.causaldiffgrn import CausalDiffGRN
from causaldiffgrn.training.trainer import CausalDiffGRNTrainer
from causaldiffgrn.data.cigs_dataset import CIGSDataModule

pl.seed_everything(42, workers=True)

# %% [markdown]
# ## 1. Load configuration

# %%
with open("../configs/cigs_human.yaml") as f:
    cfg = yaml.safe_load(f)

# Override for fast notebook demo
cfg["training"]["max_epochs"] = 5
cfg["training"]["loss"]["lambda_diffusion"] = 1.0
cfg["training"]["curriculum"]["phase1_end"] = 2
cfg["training"]["curriculum"]["phase2_end"] = 4
cfg["training"]["curriculum"]["phase3_start"] = 5
cfg["model"]["diffusion"]["T"] = 50    # short diffusion for speed
cfg["logging"]["logger"] = "csv"

print("Config loaded. Training for", cfg["training"]["max_epochs"], "epochs (demo).")

# %% [markdown]
# ## 2. Data module

# %%
data_module = CIGSDataModule(cfg)
data_module.setup()
num_genes = data_module.num_genes
print(f"Dataset loaded: {num_genes} genes.")

# %% [markdown]
# ## 3. Model instantiation

# %%
model_cfg = cfg.get("model", {})
model = CausalDiffGRN(
    num_genes=num_genes,
    encoder_cfg=model_cfg.get("encoder", {}),
    diffusion_cfg=model_cfg.get("diffusion", {}),
    causal_cfg=model_cfg.get("causal", {}),
)

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"CausalDiffGRN: {total_params:,} trainable parameters.")

# %% [markdown]
# ## 4. Training

# %%
from pytorch_lightning.callbacks import ModelCheckpoint, RichProgressBar
from pytorch_lightning.loggers import CSVLogger

lit_model = CausalDiffGRNTrainer(model=model, cfg=cfg)
csv_logger = CSVLogger("../outputs/notebook_run/", name="demo")

trainer = pl.Trainer(
    max_epochs=cfg["training"]["max_epochs"],
    logger=csv_logger,
    callbacks=[RichProgressBar()],
    enable_checkpointing=True,
    accelerator="auto",
    devices="auto",
    log_every_n_steps=1,
)

trainer.fit(lit_model, datamodule=data_module)
print("Training complete.")

# %% [markdown]
# ## 5. Loss curves

# %%
import pandas as pd

metrics_path = Path(csv_logger.log_dir) / "metrics.csv"
if metrics_path.exists():
    df = pd.read_csv(metrics_path)
    train_loss = df[df["train/loss_epoch"].notna()][["epoch", "train/loss_epoch"]]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(train_loss["epoch"], train_loss["train/loss_epoch"],
            color="#E06C75", marker="o", ms=5, label="Total loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("CausalDiffGRN training loss")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
else:
    print("No metrics CSV found yet.")

# %% [markdown]
# ## 6. Visualize predicted GRN

# %%
from causaldiffgrn.evaluation.visualize import plot_adjacency_heatmap, plot_degree_distribution

model.eval()
val_loader = data_module.val_dataloader()
batch = next(iter(val_loader))

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
batch = batch.to(device)

with torch.no_grad():
    pred_adj = model.predict_grn(batch, n_samples=5)

adj_np = pred_adj.cpu().numpy()
gene_names = getattr(batch, "gene_names", None)

fig = plot_adjacency_heatmap(
    adj_np,
    gene_names=gene_names,
    title="Predicted GRN (demo, epoch 5)",
    show_gene_labels=False,
)
plt.show()

fig2 = plot_degree_distribution(adj_np, gene_names=gene_names, threshold=0.5)
plt.show()

print(f"Predicted edges above 0.5: {(adj_np > 0.5).sum()}")
