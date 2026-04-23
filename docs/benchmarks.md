# Benchmarks

This page tracks CausalDiffGRN's performance against established GRN inference baselines.
Results are updated as experiments complete.

---

## Evaluation protocol

All methods are evaluated on identical train/val/test edge splits from the CIGS human dataset,
with negative edges sampled at a 5:1 ratio to positives.

**Primary metrics:**
- **AUROC** — area under the ROC curve
- **AUPRC** — area under the precision-recall curve (preferred for sparse GRNs)
- **EP@50 / EP@100** — early precision: fraction of true positives among top-50/100 predicted edges
- **Causal accuracy** — fraction of correctly oriented edges among true positives

---

## CIGS human holdout

> Results to be filled after training runs complete.

| Method | AUROC | AUPRC | EP@50 | EP@100 | Causal Acc. | Notes |
|---|---|---|---|---|---|---|
| Pearson correlation | — | — | — | — | N/A | Undirected baseline |
| Spearman correlation | — | — | — | — | N/A | Undirected baseline |
| GENIE3 | — | — | — | — | N/A | Random forest, undirected |
| GRNBoost2 | — | — | — | — | N/A | Gradient boosting, undirected |
| SCENIC+ | — | — | — | — | N/A | TF motif + enhancer-driven |
| DAZZLE | — | — | — | — | — | GNN baseline |
| NOTEARS-MLP | — | — | — | — | — | Causal discovery only |
| **CausalDiffGRN (ours)** | — | — | — | — | — | Full model |

---

## BEELINE benchmarks

[BEELINE](https://github.com/Murali-group/Beeline) provides curated synthetic and real GRN ground truths used extensively in the literature.

| Dataset | Organism | Method | AUROC | AUPRC |
|---|---|---|---|---|
| mESC | Mouse | CausalDiffGRN | — | — |
| hESC | Human | CausalDiffGRN | — | — |
| mCAD | Mouse | CausalDiffGRN | — | — |
| mDC | Mouse | CausalDiffGRN | — | — |

---

## Ablation study

| Config | AUROC | AUPRC | Causal Acc. | Δ vs full |
|---|---|---|---|---|
| Full model | — | — | — | — |
| No causal module (`no_causal.yaml`) | — | — | N/A | — |
| No diffusion (`no_diffusion.yaml`) | — | — | — | — |
| No GCN layers (`no_gct.yaml`) | — | — | — | — |
| No Transformer layers (`no_transformer.yaml`) | — | — | — | — |

---

## Reproducing results

```bash
# Full model
python scripts/train.py --config configs/cigs_human.yaml --seed 42

# Ablation: no causal module
python scripts/train.py --config configs/ablation/no_causal.yaml --seed 42

# Evaluate all
python scripts/evaluate.py \
    --checkpoint outputs/causaldiffgrn_cigs_human/best.ckpt \
    --benchmark cigs_holdout,beeline
```

All results use seed 42. GPU: NVIDIA A100 80GB. Training time: ~4h for 200 epochs with N=3000 genes.
