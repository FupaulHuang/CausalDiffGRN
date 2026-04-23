# Method — CausalDiffGRN

This document provides a self-contained description of the CausalDiffGRN method suitable for inclusion in a research paper methods section. It is written to complement the technical architecture description in [`architecture.md`](architecture.md).

---

## 1. Overview

CausalDiffGRN is a generative, causally-constrained framework for gene regulatory network (GRN) inference from transcriptomic data. The model integrates three components: a Graph Convolution Transformer (GCT) encoder that learns gene representations capturing both local co-expression neighborhoods and global regulatory context; a score-based diffusion process that models the GRN adjacency matrix as a sample from a learned generative distribution; and a causal structure module that constrains the output to a directed acyclic graph (DAG) and estimates edge orientation using non-Gaussian causal discovery.

---

## 2. Input Data

Let $\mathcal{D} = \{X, F, \mathcal{E}^+\}$ denote the training data, where:

- $X \in \mathbb{R}^{N \times D}$ is the log-normalized gene expression matrix across $D$ cells or samples.
- $F \in \mathbb{R}^{N \times K}$ is a matrix of auxiliary node features per gene (see Section 3).
- $\mathcal{E}^+ \subset V \times V$ is the set of known TF–target pairs from CIGS ChIP-seq annotations, used as a supervised training signal.

An initial undirected prior graph $G^0 = (V, E^0)$ is constructed by computing the Pearson correlation matrix of $X$ and retaining the top-$k$ co-expressed neighbors per gene ($k=15$).

---

## 3. Node Feature Construction

Each gene $v_i$ is represented by a feature vector:

$$f_i = [\bar{x}_i \,|\, \sigma_i \,|\, \text{TF}_i \,|\, \text{chrom}_i \,|\, \text{path}_i \,|\, \text{emb}_i]$$

where $\bar{x}_i$ and $\sigma_i$ are the mean and standard deviation of log-normalized expression; $\text{TF}_i \in \{0,1\}$ is an indicator for known transcription factors; $\text{chrom}_i$ is the mean ATAC-seq or ChIP-seq signal within 2 kb of the gene's TSS; $\text{path}_i \in \mathbb{R}^{64}$ is a pathway-context embedding derived from Reactome co-membership; and $\text{emb}_i \in \mathbb{R}^{128}$ is a gene identity embedding from a pre-trained gene language model (e.g., scGPT or Gene2Vec). The total feature dimension is $K = 196$.

---

## 4. GCT Encoder

The GCT encoder maps node features and graph structure to a latent representation $H \in \mathbb{R}^{N \times d}$. It alternates between two operations:

**Graph attention convolution.** We employ GATv2 (Brody et al., 2022), which computes dynamic attention coefficients:

$$\alpha_{ij} = \frac{\exp\left(\mathbf{a}^\top \text{LeakyReLU}\left(\mathbf{W}_1 \mathbf{h}_i + \mathbf{W}_2 \mathbf{h}_j\right)\right)}{\sum_{k \in \mathcal{N}(i)} \exp\left(\mathbf{a}^\top \text{LeakyReLU}\left(\mathbf{W}_1 \mathbf{h}_i + \mathbf{W}_2 \mathbf{h}_k\right)\right)}$$

and produces updated representations:

$$\mathbf{h}_i^{(l+1)} = \sigma\left(\sum_{j \in \mathcal{N}(i)} \alpha_{ij}^{(l)} \mathbf{W}^{(l)} \mathbf{h}_j^{(l)}\right)$$

**Global Transformer attention.** Every two GATv2 layers are followed by a Transformer encoder layer (Vaswani et al., 2017) applied over all $N$ gene representations simultaneously. This allows the model to capture long-range regulatory relationships between non-neighboring genes in the prior graph — an important property for TFs with many distal targets.

**Biological positional encoding.** Rather than sinusoidal positional encodings, we use three biologically motivated encodings concatenated before the first GATv2 layer: (i) the first 16 Laplacian eigenvectors of $G^0$, providing graph-structural context; (ii) a 64-dimensional pathway co-membership embedding; and (iii) a 16-dimensional TF family embedding (for TF genes). Non-TF genes receive a zero vector for the TF family component.

The encoder stack consists of four GATv2 layers (hidden dim $d=256$, 4 heads) interleaved with two Transformer encoder layers (8 heads, feedforward dim 512), followed by layer normalization.

---

## 5. Causal Diffusion Module

### 5.1 Graph Diffusion Process

We model the predicted GRN as a continuous-valued weighted adjacency matrix $A \in [0,1]^{N \times N}$. To capture uncertainty over the graph structure, we learn a generative model $p_\theta(A \,|\, H)$ using a denoising diffusion probabilistic model (DDPM; Ho et al., 2020) adapted for edge weight matrices.

**Forward process.** A fixed Markov chain progressively corrupts the true adjacency $A_0$ by adding Gaussian noise over $T$ timesteps:

$$q(A_t | A_{t-1}) = \mathcal{N}\!\left(A_t;\, \sqrt{1 - \beta_t}\, A_{t-1},\, \beta_t \mathbf{I}\right)$$

where $\{\beta_t\}_{t=1}^T$ is a cosine noise schedule. The marginal distribution satisfies:

$$q(A_t | A_0) = \mathcal{N}\!\left(A_t;\, \sqrt{\bar{\alpha}_t}\, A_0,\, (1 - \bar{\alpha}_t) \mathbf{I}\right), \quad \bar{\alpha}_t = \prod_{s=1}^t (1-\beta_s)$$

**Reverse process.** A neural network $\epsilon_\theta(A_t, H, t)$ is trained to predict the noise $\epsilon$ added at timestep $t$, conditioned on the GCT gene embeddings $H$ via cross-attention. The reverse denoising step is:

$$p_\theta(A_{t-1} | A_t, H) = \mathcal{N}\!\left(A_{t-1};\, \mu_\theta(A_t, H, t),\, \sigma_t^2 \mathbf{I}\right)$$

where $\mu_\theta$ is derived from $\epsilon_\theta$ by the standard DDPM reparametrization.

### 5.2 DAG Acyclicity Constraint

We impose a differentiable DAG constraint on the predicted adjacency matrix $W$ using the NOTEARS characterization (Zheng et al., 2018):

$$h(W) = \text{tr}\!\left(e^{W \circ W}\right) - d = 0$$

where $\circ$ denotes the Hadamard (element-wise) product, $d$ is the number of genes, and $e^M$ denotes the matrix exponential. This constraint equals zero if and only if $W$ encodes a DAG.

During training, this is incorporated as a soft augmented Lagrangian penalty:

$$\mathcal{L}_\text{causal}(W) = \frac{\rho}{2} h(W)^2 + \alpha \cdot h(W)$$

where $\rho$ and $\alpha$ are Lagrangian multipliers updated every $\Delta$ epochs via the standard augmented Lagrangian update rule.

### 5.3 Causal Direction Estimation

For datasets with temporal ordering or pseudo-time, **Granger causality** tests are used to assign directional scores to candidate edges: gene $i$ Granger-causes gene $j$ if past expression values of $i$ improve the prediction of $j$'s current expression beyond $j$'s own past.

For cross-sectional data, we apply **ICA-LiNGAM** (Shimizu et al., 2011), which exploits the non-Gaussianity of single-cell expression data to identify the causal ordering of genes without temporal information. The estimated causal order is used to initialize a structural prior that biases the diffusion model toward correctly oriented edges during the early phase of training.

---

## 6. Training Objective

The total training objective is:

$$\mathcal{L} = \lambda_1 \mathcal{L}_\text{diff} + \lambda_2 \mathcal{L}_\text{causal} + \lambda_3 \mathcal{L}_\text{sup}$$

**Diffusion loss** (denoising score matching):

$$\mathcal{L}_\text{diff} = \mathbb{E}_{t, A_0, \epsilon}\!\left[\left\|\epsilon - \epsilon_\theta\!\left(A_t, H, t\right)\right\|^2_F\right]$$

**Causal acyclicity loss:** The augmented Lagrangian term $\mathcal{L}_\text{causal}(W)$ described in Section 5.2.

**Supervised TF–target loss** (binary cross-entropy):

$$\mathcal{L}_\text{sup} = -\sum_{(i,j) \in \mathcal{E}^+} \log \sigma(\hat{W}_{ij}) - \sum_{(i,j) \in \mathcal{E}^-} \log\!\left(1 - \sigma(\hat{W}_{ij})\right)$$

where $\mathcal{E}^-$ is a set of sampled negative edges with a 5:1 ratio to $\mathcal{E}^+$.

**Training curriculum.** We use a three-phase curriculum: Phase 1 (epochs 1–10, warm-up) trains only $\mathcal{L}_\text{sup}$ to stabilize the encoder. Phase 2 (epochs 11–30) adds $\mathcal{L}_\text{diff}$ with linearly increasing $\lambda_1$. Phase 3 (epochs 31+) enables $\mathcal{L}_\text{causal}$ with augmented Lagrangian updates.

Default loss weights: $\lambda_1 = 1.0$, $\lambda_2 = 0.5$, $\lambda_3 = 1.0$.

---

## 7. Inference

At inference time, the GRN is obtained by running the reverse diffusion process for $T$ steps conditioned on the GCT embedding $H$ of the input expression data:

$$\hat{A}_0 = \text{Reverse}(A_T \sim \mathcal{N}(0, I),\, H,\, \epsilon_\theta,\, T)$$

Multiple samples can be drawn to estimate uncertainty: $\{\hat{A}_0^{(s)}\}_{s=1}^S$, and the ensemble mean or vote is used as the final prediction.

Post-processing: self-loops are zeroed, remaining near-cycles are resolved by topological sort, and a threshold is applied at the AUROC-optimal cutoff on the validation set.

---

## 8. Computational Complexity

For a graph with $N$ genes and $E$ prior edges:

| Module | Complexity |
|---|---|
| GATv2 per layer | $O(E \cdot d)$ |
| Transformer per layer | $O(N^2 \cdot d)$ |
| Diffusion forward/reverse ($T$ steps) | $O(T \cdot N^2)$ |
| NOTEARS $h(W)$ | $O(N^3)$ via matrix exponential |
| LiNGAM initialization | $O(N^3)$ (one-time, offline) |

For large gene sets ($N > 5000$), we recommend using the sparse approximation of the Transformer (Longformer-style local + global attention) and the DAGMA reformulation of NOTEARS (Bello et al., 2022) which reduces the acyclicity computation from $O(N^3)$ to $O(N^2)$.

---

## 9. Baselines

CausalDiffGRN is evaluated against the following baseline methods:

| Method | Type | Reference |
|---|---|---|
| GENIE3 | Random forest, undirected | Huynh-Thu et al., 2010 |
| GRNBoost2 | Gradient boosting | Moerman et al., 2019 |
| SCENIC+ | TF motif + enhancer-driven | Bravo González-Blas et al., 2023 |
| DAZZLE | Graph neural network | Shao et al., 2022 |
| DiGress | Graph diffusion | Vignac et al., 2023 |
| NOTEARS-MLP | Causal discovery only | Zheng et al., 2020 |

---

## 10. References

- Brody S., Alon U., Yahav E. (2022). How Attentive are Graph Attention Networks? ICLR 2022.
- Ho J., Jain A., Abbeel P. (2020). Denoising Diffusion Probabilistic Models. NeurIPS 2020.
- Shimizu S. et al. (2011). DirectLiNGAM. JMLR 2011.
- Vignac C. et al. (2023). DiGress: Discrete Diffusion for Graph Generation. ICLR 2023.
- Vaswani A. et al. (2017). Attention Is All You Need. NeurIPS 2017.
- Zheng X. et al. (2018). DAGs with NO TEARS. NeurIPS 2018.
- Bello K. et al. (2022). DAGMA: Learning DAGs via M-matrices. NeurIPS 2022.
