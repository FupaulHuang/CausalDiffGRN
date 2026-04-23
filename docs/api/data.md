# API Reference — Data

This page documents the public API of `causaldiffgrn.data`.

---

## CIGSDataModule

::: causaldiffgrn.data.cigs_dataset.CIGSDataModule
    options:
      show_source: true
      members:
        - __init__
        - setup
        - train_dataloader
        - val_dataloader
        - test_dataloader
        - num_genes

### CIGSGraphDataset

::: causaldiffgrn.data.cigs_dataset.CIGSGraphDataset
    options:
      show_source: true
      members:
        - __init__
        - __len__
        - __getitem__

---

## Graph builder

::: causaldiffgrn.data.graph_builder.build_graph
    options:
      show_source: true

::: causaldiffgrn.data.graph_builder.save_graph

::: causaldiffgrn.data.graph_builder.load_graph

---

## Feature encoder

::: causaldiffgrn.data.feature_encoder.build_node_features
    options:
      show_source: true

::: causaldiffgrn.data.feature_encoder.compute_chromatin_scores

::: causaldiffgrn.data.feature_encoder.load_pathway_embeddings

::: causaldiffgrn.data.feature_encoder.compute_spectral_encoding

---

## Transforms

::: causaldiffgrn.data.transforms.DropEdge
    options:
      members: [__init__, __call__]

::: causaldiffgrn.data.transforms.FeatureMask
    options:
      members: [__init__, __call__]

::: causaldiffgrn.data.transforms.GaussianNoise
    options:
      members: [__init__, __call__]

::: causaldiffgrn.data.transforms.NegEdgeResample
    options:
      members: [__init__, __call__]

::: causaldiffgrn.data.transforms.get_train_transforms

---

## Default feature dimension

The default node feature vector has dimension **196**, composed as:

| Feature | Columns | Dim |
|---|---|---|
| Expression mean (log-norm) | 0 | 1 |
| Expression std | 1 | 1 |
| TF indicator flag | 2 | 1 |
| Chromatin accessibility | 3 | 1 |
| Pathway co-membership embedding | 4–67 | 64 |
| Gene identity embedding (Gene2Vec/scGPT) | 68–195 | 128 |
| **Total** | | **196** |

This dimension is set in `configs/default.yaml` under `model.encoder.input_dim`.
Changing any embedding dimension requires updating both the config and the
`build_node_features()` call in `scripts/preprocess.py`.
