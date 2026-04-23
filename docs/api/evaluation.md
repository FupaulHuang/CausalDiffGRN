# API Reference — Evaluation

This page documents the public API of `causaldiffgrn.evaluation`.

---

## Metrics

### evaluate_grn

::: causaldiffgrn.evaluation.metrics.evaluate_grn
    options:
      show_source: true

### GRNMetrics

::: causaldiffgrn.evaluation.metrics.GRNMetrics
    options:
      show_source: false
      members:
        - to_dict
        - __str__

**Fields:**

| Field | Type | Description |
|---|---|---|
| `auroc` | float | Area under ROC curve |
| `auprc` | float | Area under precision-recall curve |
| `early_precision_50` | float | Precision of top-50 predicted edges |
| `early_precision_100` | float | Precision of top-100 predicted edges |
| `causal_accuracy` | float \| None | Fraction of correctly oriented TPs |
| `shd` | int \| None | Structural Hamming distance to ground truth |
| `f1` | float | F1 at optimal threshold |
| `precision` | float | Precision at optimal threshold |
| `recall` | float | Recall at optimal threshold |
| `threshold_used` | float | Threshold applied for binarization |

---

## Benchmarks

::: causaldiffgrn.evaluation.benchmarks.benchmark_all_baselines
    options:
      show_source: true

::: causaldiffgrn.evaluation.benchmarks.run_genie3

::: causaldiffgrn.evaluation.benchmarks.run_grnboost2

::: causaldiffgrn.evaluation.benchmarks.run_correlation_baseline

---

## Visualization

::: causaldiffgrn.evaluation.visualize.plot_grn_network
    options:
      show_source: true

::: causaldiffgrn.evaluation.visualize.plot_adjacency_heatmap

::: causaldiffgrn.evaluation.visualize.plot_degree_distribution

::: causaldiffgrn.evaluation.visualize.plot_auroc_auprc_curves

::: causaldiffgrn.evaluation.visualize.export_edge_list

---

## Output edge list format

The `export_edge_list()` function and `scripts/infer.py` produce a ranked
CSV with the following columns:

| Column | Type | Description |
|---|---|---|
| `rank` | int | Rank by predicted weight (1 = strongest) |
| `source_gene` | str | Regulator gene symbol |
| `target_gene` | str | Target gene symbol |
| `weight` | float | Predicted regulatory weight in [0, 1] |
| `is_tf_source` | bool \| None | Whether source is a known TF |

Edges are sorted in descending weight order. Self-loops are excluded.
Use `--threshold` in `scripts/infer.py` to control the minimum weight.
