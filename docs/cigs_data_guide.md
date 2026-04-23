# CIGS Data Guide

This document describes how to access the CIGS (Cell Identity Gene Signatures) database, what data types are available, and how they are preprocessed for use in CausalDiffGRN.

CIGS homepage: [https://cigs.iomicscloud.com/](https://cigs.iomicscloud.com/)

---

## 1. Available Data Types

| Data type | Format | Usage |
|---|---|---|
| scRNA-seq expression matrices | `.h5ad` (AnnData) or `.csv` | Node features, expression profiles |
| Bulk RNA-seq | `.tsv` | Supplementary expression context |
| TF annotation tables | `.tsv` / API JSON | TF node labeling |
| ChIP-seq peak files | `.bed` / `.narrowPeak` | TF binding site features |
| Known TF–target pairs | `.tsv` | Training supervision signal |
| Cell type metadata | `.tsv` | Stratified splits, cell-type-specific GRNs |

---

## 2. Data Download

### 2.1 Automated download script

The script `data/download_cigs.py` handles downloading and organizing data from CIGS:

```bash
python data/download_cigs.py \
    --organism human \
    --data_types scrna,chipseq,tf_annotations \
    --cell_types all \
    --output_dir data/raw/
```

**Arguments:**

| Argument | Options | Default | Description |
|---|---|---|---|
| `--organism` | `human`, `mouse` | `human` | Target organism |
| `--data_types` | `scrna`, `bulk`, `chipseq`, `tf_annotations` | `scrna,tf_annotations` | Comma-separated data types |
| `--cell_types` | `all` or specific names | `all` | Filter by cell type |
| `--output_dir` | path | `data/raw/` | Output directory |
| `--api_key` | string | from env `CIGS_API_KEY` | API authentication key |

### 2.2 API Key

Register at [https://cigs.iomicscloud.com/](https://cigs.iomicscloud.com/) to obtain an API key. Set it as an environment variable:

```bash
export CIGS_API_KEY="your_api_key_here"
```

Or pass it directly via `--api_key`.

### 2.3 Expected directory structure after download

```
data/raw/
├── scrna/
│   ├── human_scrna_<dataset_id>.h5ad
│   └── ...
├── chipseq/
│   ├── human_<TF_name>_chipseq.bed
│   └── ...
├── tf_annotations/
│   ├── human_tf_list.tsv
│   └── human_tf_target_pairs.tsv
└── metadata/
    └── dataset_registry.json
```

---

## 3. Data Preprocessing

### 3.1 scRNA-seq preprocessing

Run `scripts/preprocess.py` to process raw scRNA-seq data into AnnData objects with normalized expression and quality-filtered cells:

```bash
python scripts/preprocess.py \
    --config configs/cigs_human.yaml \
    --input data/raw/ \
    --output data/processed/
```

**Steps performed:**
1. Quality filtering: remove cells with <200 genes or >5% mitochondrial reads.
2. Normalization: `scanpy.pp.normalize_total` (target sum 1e4), then `log1p`.
3. Highly variable gene selection: top 3000 HVGs by Seurat v3 method.
4. PCA (50 components) and UMAP for exploratory visualization.
5. Construction of kNN co-expression graph (k=15, cosine similarity).

### 3.2 ChIP-seq feature integration

ChIP-seq peak files (`.bed`) are processed to produce per-gene TF binding scores:

1. Peaks are annotated to gene promoter regions (±2 kb from TSS) using `pybedtools`.
2. A TF–gene binding matrix is constructed: entry (i, j) = 1 if TF $i$ has a ChIP-seq peak within 2 kb of gene $j$'s TSS.
3. Binding scores are further weighted by peak signal strength (if available).

This matrix is stored as a sparse feature used both for node feature construction and as a structural prior for the graph.

### 3.3 TF–target pair labels

Known TF–target pairs from CIGS serve as the primary supervised training signal:

```
data/raw/tf_annotations/human_tf_target_pairs.tsv
```

Format:
```
TF_gene    target_gene    evidence_type    score
TP53       CDKN1A         ChIP-seq         0.95
MYC        CDK4           ChIP-seq,motif   0.87
...
```

These pairs are split into:
- **Train positives:** 80% of known pairs (stratified by TF)
- **Validation positives:** 10%
- **Test positives:** 10%

Negative pairs are sampled from gene pairs with no known interaction and low co-expression (Pearson |r| < 0.2).

---

## 4. Processed Data Format

After preprocessing, each dataset produces a directory:

```
data/processed/<dataset_id>/
├── graph.pt             # PyG Data object (nodes, edges, features)
├── expression.h5ad      # Processed AnnData object
├── tf_binding.npz       # Sparse TF–gene binding matrix
├── splits.json          # Train/val/test edge splits
└── metadata.json        # Dataset statistics and config
```

The `graph.pt` file is a `torch_geometric.data.Data` object with the following attributes:

| Attribute | Shape | Description |
|---|---|---|
| `x` | `[N, 196]` | Node feature matrix |
| `edge_index` | `[2, E]` | Prior co-expression edge index |
| `edge_attr` | `[E, 1]` | Edge weights (correlation) |
| `pos_edge_index` | `[2, P]` | Known TF–target positive edges |
| `neg_edge_index` | `[2, Q]` | Sampled negative edges |
| `tf_mask` | `[N]` | Boolean: True if node is a known TF |
| `gene_names` | list | Gene symbol list (length N) |

---

## 5. Data Splits and Reproducibility

All splits are seeded and recorded in `splits.json`. To reproduce the exact train/val/test split used in the paper:

```bash
python scripts/preprocess.py \
    --config configs/cigs_human.yaml \
    --seed 42
```

The seed controls:
- Negative edge sampling
- Train/val/test edge stratification
- Graph augmentation during training (dropout, noise)

---

## 6. Known Data Limitations

- **Sparsity:** scRNA-seq data is highly sparse (>90% zeros). This affects co-expression graph quality for lowly expressed genes. Consider using imputed expression (MAGIC, SAVER) as an optional preprocessing step.
- **Cell type heterogeneity:** Mixed cell-type populations can produce spurious co-expression edges. We recommend preprocessing per cell type cluster using Leiden clustering.
- **ChIP-seq species gap:** Not all TFs have human ChIP-seq data in CIGS. For TFs without ChIP-seq, binding sites are estimated from motif scanning (FIMO, JASPAR).
- **Label noise:** Known TF–target pairs from databases have varying experimental support. Evidence type weighting (`ChIP-seq` > `motif` > `co-expression`) is applied during training.

---

## 7. Supplementary Datasets (optional)

CausalDiffGRN can also incorporate data from the following public sources for validation or pre-training:

| Dataset | URL | Usage |
|---|---|---|
| ENCODE ChIP-seq | https://www.encodeproject.org/ | Independent TF binding validation |
| JASPAR 2024 | https://jaspar.elixir.no/ | TF motif binding site estimation |
| MSigDB / Reactome | https://www.gsea-msigdb.org/ | Pathway embeddings |
| BEELINE benchmarks | https://github.com/Murali-group/Beeline | GRN evaluation ground truths |
| Human TF DB v3 | http://humantfdb.sysu.edu.cn/ | TF family annotations |

See `data/download_cigs.py --help` for flags to include these supplementary sources.
