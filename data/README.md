# Data Directory

This directory stores raw and processed data for CausalDiffGRN.

**Raw and processed data files are excluded from version control** (see `.gitignore`).
Only scripts and configuration files are committed.

## Directory Structure

```
data/
├── README.md               ← this file
├── download_cigs.py        ← download script for CIGS database
│
├── raw/                    ← gitignored — populated by download_cigs.py
│   ├── scrna/              ← scRNA-seq .h5ad files
│   ├── chipseq/            ← ChIP-seq .bed files
│   ├── tf_annotations/     ← TF list and TF–target pair TSVs
│   └── metadata/
│       └── dataset_registry.json
│
└── processed/              ← gitignored — populated by scripts/preprocess.py
    └── <dataset_id>/
        ├── graph.pt        ← PyG Data object
        ├── expression.h5ad ← normalized AnnData
        ├── splits.json     ← train/val/test edge splits
        └── metadata.json   ← dataset statistics
```

## Setup Instructions

### 1. Obtain a CIGS API key

Register at [https://cigs.iomicscloud.com/](https://cigs.iomicscloud.com/) and
obtain an API key. Set it as an environment variable:

```bash
export CIGS_API_KEY="your_api_key_here"
```

### 2. Download raw data

```bash
python data/download_cigs.py \
    --organism human \
    --data_types scrna,chipseq,tf_annotations \
    --output_dir data/raw/
```

### 3. Preprocess

```bash
python scripts/preprocess.py \
    --config configs/cigs_human.yaml \
    --input data/raw/ \
    --output data/processed/
```

After preprocessing, you should see one subdirectory per dataset under
`data/processed/`, each containing `graph.pt`, `expression.h5ad`, and
`splits.json`.

## Supplementary Datasets

For BEELINE benchmark evaluation, download and preprocess the BEELINE data:

```bash
# Clone BEELINE repository
git clone https://github.com/Murali-group/Beeline.git data/beeline_source/

# Then preprocess into the expected format:
# (TODO: add beeline_preprocess.py script)
```

## Data Sizes (approximate)

| Data type | Approximate size |
|---|---|
| scRNA-seq (human, all CIGS datasets) | ~5–20 GB |
| ChIP-seq BED files (all TFs) | ~1–5 GB |
| TF annotations | ~10 MB |
| Processed graph.pt files | ~100 MB–1 GB |

Ensure sufficient disk space before downloading.
