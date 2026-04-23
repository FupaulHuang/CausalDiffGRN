# CausalDiffGRN

**CausalDiffGRN** is a novel gene regulatory network (GRN) inference framework combining Graph Convolution Transformers, score-based diffusion, and causal structure learning to reconstruct directed, weighted regulatory networks from transcriptomic data.

---

## Why CausalDiffGRN?

Existing GRN methods face three key limitations:

| Limitation | How CausalDiffGRN addresses it |
|---|---|
| Local co-expression only | GCT encoder: GATv2 + Transformer for both local and global gene interactions |
| No uncertainty modeling | Score-based diffusion generates a distribution over adjacency matrices |
| Correlation ≠ causation | NOTEARS DAG constraint + LiNGAM causal direction estimation |

---

## Quick start

```bash
# 1. Install
pip install -e ".[dev]"

# 2. Download CIGS data
python data/download_cigs.py --organism human --data_types scrna,chipseq,tf_annotations

# 3. Preprocess
python scripts/preprocess.py --config configs/cigs_human.yaml

# 4. Train
python scripts/train.py --config configs/cigs_human.yaml

# 5. Evaluate
python scripts/evaluate.py --checkpoint outputs/run_001/best.ckpt

# 6. Infer GRN on new data
python scripts/infer.py --checkpoint outputs/run_001/best.ckpt --expression my_data.h5ad
```

---

## Documentation

- [CIGS Data Guide](cigs_data_guide.md) — how to download and preprocess CIGS data
- [Architecture](architecture.md) — full technical description of each model component
- [Method](method.md) — self-contained methods section suitable for a paper
- [Contributing](contributing.md) — development workflow and code standards

---

## Citation

```bibtex
@misc{causaldiffgrn2025,
  title   = {CausalDiffGRN: Graph Convolution Transformer with Causal Diffusion
             for Gene Regulatory Network Inference},
  author  = {Your Name and Collaborators},
  year    = {2025},
  url     = {https://github.com/<your-org>/CausalDiffGRN}
}
```
