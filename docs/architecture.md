# Architecture — CausalDiffGRN

This document describes the full technical design of CausalDiffGRN, covering each module, the mathematical formulation, and the rationale behind key design choices.

---

## 1. Problem Formulation

Let $G = (V, E)$ be a gene graph where each node $v_i \in V$ represents a gene, and each directed edge $(v_i, v_j) \in E$ represents a regulatory interaction from gene $i$ to gene $j$ with weight $w_{ij} \in \mathbb{R}$.

Given an expression matrix $X \in \mathbb{R}^{N \times D}$ (N genes, D samples/cells) and auxiliary node features $F \in \mathbb{R}^{N \times K}$ (TF binding sites, chromatin accessibility, pathway membership), our goal is to infer the weighted adjacency matrix $\hat{A} \in \mathbb{R}^{N \times N}$ such that $\hat{A}_{ij}$ captures the causal regulatory strength from gene $i$ to gene $j$.

The true GRN is assumed to be a **directed acyclic graph (DAG)** or a near-acyclic graph with feedback loops encoded as lagged interactions.

---

## 2. Input Representation

### 2.1 Graph Construction (`causaldiffgrn/data/graph_builder.py`)

An initial undirected graph is constructed from expression data:

- **Nodes:** One node per gene, filtered for minimum expression threshold.
- **Edges (prior):** A k-nearest-neighbor (kNN) graph is built on the correlation matrix of expression profiles, retaining the top-k correlated gene pairs per gene (default k=15). This serves as a prior connectivity structure.
- **TF subgraph:** Known TF genes (from CIGS annotations) are flagged as potential source nodes. TF–target candidate edges are added based on ChIP-seq peak co-occurrence.

### 2.2 Node Features (`causaldiffgrn/data/feature_encoder.py`)

Each node is represented by a concatenated feature vector:

```
f_i = [expr_mean | expr_std | TF_flag | chromatin_score | pathway_embedding]
```

| Feature | Dimension | Source |
|---|---|---|
| Expression mean (log-normalized) | 1 | scRNA-seq / CIGS |
| Expression standard deviation | 1 | scRNA-seq / CIGS |
| TF indicator flag | 1 | CIGS TF annotations |
| Chromatin accessibility score | 1 | ATAC-seq / ChIP-seq |
| Pathway embedding (Reactome/MSigDB) | 64 | Pre-trained embedding |
| Gene2Vec or scGPT embedding | 128 | Pre-trained model |

Total initial node feature dimension: **196**.

### 2.3 Bio-aware Positional Encoding (`causaldiffgrn/layers/bio_encoding.py`)

Standard sinusoidal positional encodings are not meaningful for gene graphs. Instead, we use:

- **Pathway membership encoding:** A 64-dimensional embedding trained on Reactome pathway co-membership matrices.
- **Graph spectral encoding:** The first 16 Laplacian eigenvectors of the gene co-expression graph, providing structural positional context.
- **TF family encoding:** A learned 16-dimensional embedding for TF family membership (zinc finger, bHLH, homeodomain, etc.).

---

## 3. GCT Encoder

**File:** `causaldiffgrn/models/gct_encoder.py`

The GCT encoder alternates between graph convolution layers (local neighborhood aggregation) and transformer attention layers (global gene–gene attention).

### 3.1 Graph Convolution Layer

We use GATv2Conv (Graph Attention Network v2) for message passing:

```
h_i^{(l+1)} = σ( Σ_{j ∈ N(i)} α_{ij}^{(l)} · W^{(l)} h_j^{(l)} )
```

where attention coefficients α_{ij} are computed as:

```
α_{ij} = softmax_j( a^T · LeakyReLU(W_1 h_i + W_2 h_j) )
```

GATv2 is preferred over GATv1 because it computes dynamic attention (the query depends on both source and target), which is more expressive for asymmetric regulatory relationships.

### 3.2 Transformer Attention Layer

After every 2 GATv2 layers, a full Transformer encoder layer is applied across all gene representations:

```
H' = TransformerEncoder(H)   where H ∈ R^{N × d_model}
```

Multi-head self-attention allows each gene to attend to all other genes simultaneously, capturing long-range co-regulation patterns that neighborhood aggregation would require many hops to reach.

### 3.3 Encoder Stack

Default configuration (adjustable in `configs/default.yaml`):

```
Input projection: 196 → 256
GATv2 (256, heads=4)
GATv2 (256, heads=4)
TransformerEncoderLayer (d_model=256, nhead=8, dim_ff=512)
GATv2 (256, heads=4)
GATv2 (256, heads=4)
TransformerEncoderLayer (d_model=256, nhead=8, dim_ff=512)
LayerNorm → output H ∈ R^{N × 256}
```

---

## 4. Causal Diffusion Module

**File:** `causaldiffgrn/models/diffusion.py`, `causaldiffgrn/models/causal_module.py`

### 4.1 Score-based Diffusion on Adjacency Matrices

We model the GRN adjacency matrix $A$ as a sample from a learned generative distribution $p_\theta(A | H)$ where $H$ is the GCT encoder output.

We follow the **Denoising Diffusion Probabilistic Model (DDPM)** formulation adapted for graphs:

**Forward process** (adds noise to the true adjacency $A_0$):
```
q(A_t | A_{t-1}) = N(A_t; √(1-β_t) A_{t-1}, β_t I)
```

**Reverse process** (learned denoising):
```
p_θ(A_{t-1} | A_t, H) = N(A_{t-1}; μ_θ(A_t, H, t), Σ_θ)
```

The denoising network $\mu_\theta$ takes as input:
- The noisy adjacency $A_t$ (flattened edge features)
- The GCT node embeddings $H$ (via cross-attention)
- The diffusion timestep $t$ (sinusoidal embedding)

This design is inspired by DiGress (Vignac et al., 2023) but adapted for directed weighted edges.

### 4.2 Causal DAG Prior

A key constraint is that the predicted GRN should form a DAG (no cyclic regulatory loops, or minimally cyclic). We enforce this via the **NOTEARS acyclicity constraint** (Zheng et al., 2018):

```
h(W) = tr(e^{W ∘ W}) - d = 0
```

where $W$ is the predicted weighted adjacency matrix, $d$ is the number of genes, and $\circ$ denotes element-wise product. $h(W) = 0$ if and only if $W$ corresponds to a DAG.

This is used as a **soft constraint** during training (added to the loss as a Lagrangian term) rather than hard projection, to allow gradient flow.

### 4.3 Directionality Estimation (Granger + LiNGAM)

To orient undirected candidate edges, we employ two complementary strategies:

**Granger causality (temporal data):**
For time-series or pseudo-time ordered single-cell data, Granger causality tests whether past values of gene $i$ improve prediction of gene $j$ beyond its own past values. This provides a soft directional prior.

**ICA-LiNGAM (non-Gaussian data):**
For cross-sectional expression data, we use the LiNGAM (Linear Non-Gaussian Acyclic Model) assumption: under non-Gaussian noise, the causal direction is identifiable. We use the `lingam` Python package for initialization and provide the estimated causal order as a structural prior to the diffusion module.

The causal direction scores are incorporated as edge features in the initial graph construction step.

---

## 5. Training Objectives

**File:** `causaldiffgrn/losses/combined_loss.py`

The total training loss is a weighted combination of three terms:

```
L_total = λ_1 · L_diffusion + λ_2 · L_causal + λ_3 · L_supervised
```

### 5.1 Diffusion ELBO (L_diffusion)

The variational lower bound on the log-likelihood of the observed adjacency structure:

```
L_diffusion = E_q [ Σ_t || ε - ε_θ(A_t, H, t) ||² ]
```

This is the standard denoising score matching objective — predicting the noise $\epsilon$ added at timestep $t$.

### 5.2 Causal Acyclicity Loss (L_causal)

An augmented Lagrangian penalty enforcing the NOTEARS constraint:

```
L_causal = ρ/2 · h(W)² + α · h(W)
```

where $\rho$ and $\alpha$ are Lagrangian multipliers updated every `causal_update_interval` epochs.

### 5.3 Supervised TF–Target Loss (L_supervised)

Binary cross-entropy over known TF–target pairs from CIGS:

```
L_supervised = - Σ_{(i,j) ∈ known} [ y_{ij} log(σ(Ŵ_{ij})) + (1-y_{ij}) log(1-σ(Ŵ_{ij})) ]
```

Known positive edges come from CIGS ChIP-seq annotations. Negative edges are sampled randomly with a 5:1 negative-to-positive ratio.

### 5.4 Loss Weights and Training Curriculum

Default: `λ_1 = 1.0, λ_2 = 0.5, λ_3 = 1.0`.

We use a **curriculum schedule**: start with only $L_{supervised}$ for the first 10 epochs (warm-up), then gradually increase $\lambda_1$ and $\lambda_2$ to allow the diffusion and causal modules to train on top of a stable encoder.

---

## 6. Model Output and Post-processing

The model outputs a continuous-valued matrix $\hat{A} \in [0, 1]^{N \times N}$ where $\hat{A}_{ij}$ is the predicted probability of a regulatory edge from gene $i$ to gene $j$.

**Post-processing steps:**
1. Threshold at a cutoff (default 0.5, tunable via AUROC-optimal threshold on validation set).
2. Apply topological sort to resolve any remaining near-cyclic structures.
3. Filter self-loops ($\hat{A}_{ii} = 0$).
4. Optionally restrict edges to TF-source only: zero out rows where gene $i$ is not a known or predicted TF.

---

## 7. Evaluation Protocol

**File:** `causaldiffgrn/evaluation/metrics.py`

| Metric | Description |
|---|---|
| AUROC | Area under ROC curve for edge presence prediction |
| AUPRC | Area under precision-recall curve (preferred for sparse GRNs) |
| Early precision (EP@k) | Precision of top-k ranked edges |
| Causal accuracy | Fraction of correctly oriented edges among true positives |
| Structural Hamming distance (SHD) | Edit distance between predicted and true DAG |
| F1 (edge-level) | Harmonic mean of precision and recall at optimal threshold |

Evaluation is performed against:
- CIGS held-out ChIP-seq labels
- BEELINE benchmark datasets (mCAD, hESC, mDC, mESC)
- ENCODE ChIP-seq (independent validation)

---

## 8. Ablation Study Design

Four ablation configs are provided in `configs/ablation/`:

| Config | Description |
|---|---|
| `no_causal.yaml` | Remove NOTEARS + LiNGAM; undirected diffusion only |
| `no_diffusion.yaml` | Remove diffusion; discriminative edge classifier only |
| `no_gct.yaml` | Replace GCT with plain GCN (no transformer layers) |
| `no_transformer.yaml` | Replace GCT with plain Transformer (no GCN layers) |

---

## 9. Key Design Decisions

**Why GATv2 over GCNConv?** GATv2 computes dynamic attention per pair, making it more expressive than isotropic GCN aggregation. For GRNs where edge directionality and strength are heterogeneous, dynamic attention is critical.

**Why DDPM over flow-matching?** DDPM has more established theory for discrete-like (sparse) distributions. Discrete graph diffusion (DiGress-style) is also being explored in the `dev` branch.

**Why soft NOTEARS vs. projection?** Hard DAG projection (Cholesky-based) breaks gradient flow and is numerically unstable for large N. The augmented Lagrangian approach allows joint optimization with the encoder.

**Why cross-attention between $A_t$ and $H$?** Conditioning the denoising network on gene embeddings allows the diffusion to respect gene identity — different genes should have different regulatory programs even at the same noise level.
