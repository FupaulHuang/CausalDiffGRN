# API Reference — Models

This page documents the public API of `causaldiffgrn.models`.

---

## CausalDiffGRN

::: causaldiffgrn.models.causaldiffgrn.CausalDiffGRN
    options:
      show_source: true
      show_root_heading: true
      members:
        - __init__
        - forward
        - predict_grn

---

## GCTEncoder

::: causaldiffgrn.models.gct_encoder.GCTEncoder
    options:
      show_source: true
      members:
        - __init__
        - forward

### GCTLayer

::: causaldiffgrn.models.gct_encoder.GCTLayer
    options:
      show_source: false
      members:
        - __init__
        - forward

---

## GRNDiffusion

::: causaldiffgrn.models.diffusion.GRNDiffusion
    options:
      show_source: true
      members:
        - __init__
        - q_sample
        - p_losses
        - sample

### Noise schedules

::: causaldiffgrn.models.diffusion.cosine_beta_schedule

::: causaldiffgrn.models.diffusion.linear_beta_schedule

---

## Causal module

::: causaldiffgrn.models.causal_module.CausalLoss
    options:
      show_source: true
      members:
        - __init__
        - forward
        - update_multipliers
        - converged

::: causaldiffgrn.models.causal_module.notears_h

::: causaldiffgrn.models.causal_module.estimate_causal_order_lingam

::: causaldiffgrn.models.causal_module.causal_order_to_mask

::: causaldiffgrn.models.causal_module.granger_edge_scores

---

## Layers

### GraphTransformerLayer

::: causaldiffgrn.layers.graph_transformer.GraphTransformerLayer
    options:
      show_source: true
      members:
        - __init__
        - forward

### GCN variants (for ablations)

::: causaldiffgrn.layers.gcn_layer.NormalizedGCNLayer

::: causaldiffgrn.layers.gcn_layer.ResGCNLayer

### BioPositionalEncoding

::: causaldiffgrn.layers.bio_encoding.BioPositionalEncoding
    options:
      members:
        - __init__
        - forward
