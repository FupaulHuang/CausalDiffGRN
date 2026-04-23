"""
evaluate.py — Evaluate a trained CausalDiffGRN checkpoint.

Usage:
    python scripts/evaluate.py \\
        --checkpoint outputs/run_001/best.ckpt \\
        --data_dir   data/processed/ \\
        --output_dir outputs/run_001/eval/ \\
        --benchmark  beeline,cigs_holdout \\
        --metrics    auroc,auprc,causal_acc,f1
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch
import numpy as np
import pandas as pd
import yaml

from causaldiffgrn.models.causaldiffgrn import CausalDiffGRN
from causaldiffgrn.training.trainer import CausalDiffGRNTrainer
from causaldiffgrn.data.cigs_dataset import CIGSDataModule
from causaldiffgrn.evaluation.metrics import evaluate_grn, GRNMetrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


def load_model_from_checkpoint(ckpt_path: str) -> tuple[CausalDiffGRN, dict]:
    """Load CausalDiffGRNTrainer from a Lightning checkpoint."""
    logger.info(f"Loading checkpoint: {ckpt_path}")
    lit_model = CausalDiffGRNTrainer.load_from_checkpoint(ckpt_path)
    return lit_model.model, lit_model.cfg


def evaluate_on_split(
    model: CausalDiffGRN,
    data_module: CIGSDataModule,
    split: str = "test",
    n_samples: int = 10,
    threshold: float | str = "optimal",
) -> dict[str, GRNMetrics]:
    """
    Run evaluation on a given data split.
    Returns a dict mapping dataset_id → GRNMetrics.
    """
    model.eval()
    device = next(model.parameters()).device

    loader_fn = {
        "train": data_module.train_dataloader,
        "val":   data_module.val_dataloader,
        "test":  data_module.test_dataloader,
    }[split]

    results: dict[str, GRNMetrics] = {}

    for batch in loader_fn():
        batch = batch.to(device)
        dataset_id = getattr(batch, "dataset_id", "unknown")

        with torch.no_grad():
            pred_adj = model.predict_grn(batch, n_samples=n_samples)

        metrics = evaluate_grn(
            pred_adj=pred_adj,
            true_pos_edges=batch.pos_edge_index.cpu().numpy(),
            true_neg_edges=batch.neg_edge_index.cpu().numpy(),
            threshold=threshold,
        )

        logger.info(f"\n=== {dataset_id} ({split}) ===\n{metrics}")
        results[str(dataset_id)] = metrics

    return results


def evaluate_beeline(
    model: CausalDiffGRN,
    beeline_dir: Path,
    device: torch.device,
    n_samples: int = 10,
) -> dict[str, GRNMetrics]:
    """
    Evaluate on BEELINE benchmark datasets.

    BEELINE benchmark datasets should be preprocessed into graph.pt + splits.json
    and stored in beeline_dir/<dataset_name>/.
    See: https://github.com/Murali-group/Beeline
    """
    results = {}
    if not beeline_dir.exists():
        logger.warning(
            f"BEELINE directory not found: {beeline_dir}. Skipping BEELINE evaluation.\n"
            "To run BEELINE benchmarks, preprocess BEELINE data and place it in "
            f"{beeline_dir}/<dataset_name>/graph.pt"
        )
        return results

    from causaldiffgrn.data.graph_builder import load_graph

    for ds_dir in sorted(beeline_dir.iterdir()):
        if not (ds_dir / "graph.pt").exists():
            continue
        data = load_graph(ds_dir / "graph.pt").to(device)

        splits_path = ds_dir / "splits.json"
        if not splits_path.exists():
            logger.warning(f"No splits.json in {ds_dir}; skipping.")
            continue

        with open(splits_path) as f:
            splits = json.load(f)

        test_split = splits.get("test", splits.get("all", None))
        if test_split is None:
            continue

        data.pos_edge_index = torch.tensor(test_split["pos_edges"], dtype=torch.long, device=device)
        data.neg_edge_index = torch.tensor(test_split["neg_edges"], dtype=torch.long, device=device)

        with torch.no_grad():
            pred_adj = model.predict_grn(data, n_samples=n_samples)

        metrics = evaluate_grn(
            pred_adj=pred_adj,
            true_pos_edges=data.pos_edge_index.cpu().numpy(),
            true_neg_edges=data.neg_edge_index.cpu().numpy(),
        )

        logger.info(f"\n=== BEELINE: {ds_dir.name} ===\n{metrics}")
        results[ds_dir.name] = metrics

    return results


def save_results(results: dict[str, dict[str, GRNMetrics]], output_dir: Path) -> None:
    """Save evaluation results as JSON and CSV summary."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # JSON: full results
    json_results = {}
    for benchmark, dataset_results in results.items():
        json_results[benchmark] = {
            ds_id: metrics.to_dict()
            for ds_id, metrics in dataset_results.items()
        }

    with open(output_dir / "results.json", "w") as f:
        json.dump(json_results, f, indent=2)

    # CSV: summary table
    rows = []
    for benchmark, dataset_results in results.items():
        for ds_id, m in dataset_results.items():
            row = {"benchmark": benchmark, "dataset": ds_id}
            row.update(m.to_dict())
            rows.append(row)

    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(output_dir / "results_summary.csv", index=False)
        logger.info(f"\nResults summary:\n{df.to_string(index=False)}")

    logger.info(f"Results saved to {output_dir}.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a CausalDiffGRN checkpoint.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", required=True, help="Path to Lightning checkpoint.")
    parser.add_argument("--data_dir", default="data/processed/", help="Processed data directory.")
    parser.add_argument("--output_dir", default=None, help="Where to save results.")
    parser.add_argument(
        "--benchmark",
        default="cigs_holdout",
        help="Comma-separated benchmarks to run: cigs_holdout, beeline",
    )
    parser.add_argument("--beeline_dir", default="data/beeline/", help="BEELINE data directory.")
    parser.add_argument("--n_samples", type=int, default=10, help="Diffusion ensemble samples.")
    parser.add_argument("--threshold", default="optimal", help="Edge binarization threshold.")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--device", default="auto", help="cuda / cpu / auto.")
    args = parser.parse_args()

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    logger.info(f"Using device: {device}")

    # Load model
    model, cfg = load_model_from_checkpoint(args.checkpoint)
    model = model.to(device)
    model.eval()

    # Output directory
    if args.output_dir is None:
        ckpt_dir = Path(args.checkpoint).parent
        output_dir = ckpt_dir / "eval"
    else:
        output_dir = Path(args.output_dir)

    benchmarks = [b.strip() for b in args.benchmark.split(",")]
    all_results: dict[str, dict[str, GRNMetrics]] = {}

    # CIGS holdout evaluation
    if "cigs_holdout" in benchmarks:
        logger.info("=== Evaluating on CIGS holdout test set ===")
        cfg.setdefault("data", {})["data_dir"] = args.data_dir
        data_module = CIGSDataModule(cfg)
        data_module.setup(stage="test")

        cigs_results = evaluate_on_split(
            model=model,
            data_module=data_module,
            split=args.split,
            n_samples=args.n_samples,
            threshold=args.threshold,
        )
        all_results["cigs_holdout"] = cigs_results

    # BEELINE evaluation
    if "beeline" in benchmarks:
        logger.info("=== Evaluating on BEELINE benchmarks ===")
        beeline_results = evaluate_beeline(
            model=model,
            beeline_dir=Path(args.beeline_dir),
            device=device,
            n_samples=args.n_samples,
        )
        if beeline_results:
            all_results["beeline"] = beeline_results

    # Save
    save_results(all_results, output_dir)


if __name__ == "__main__":
    main()
