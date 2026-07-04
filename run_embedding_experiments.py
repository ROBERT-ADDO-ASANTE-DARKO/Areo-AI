#!/usr/bin/env python3
"""
Run fine-tuning experiments for multiple embedding models and compare NDCG@10.

Usage:
    python run_embedding_experiments.py
    python run_embedding_experiments.py --epochs 15 --dry-run
"""

import subprocess
import json
import os
import glob
import argparse
from datetime import datetime

BASE_DIR = "/teamspace/studios/this_studio/Areo-AI"
DATASET = f"{BASE_DIR}/datasets/finetune_dataset.json"
EVAL_DATASET = f"{BASE_DIR}/datasets/ir_eval_dataset_train.json"
OUTPUT_DIR = f"{BASE_DIR}/models"

# Models: (model_id, matryoshka_dims)
EXPERIMENTS = [
    ("all-MiniLM-L12-v2",               [384, 256, 128, 64]),
    ("msmarco-distilbert-base-v4",       [768, 512, 256, 128, 64]),
    ("multi-qa-mpnet-base-dot-v1",       [768, 512, 256, 128, 64]),
    ("multi-qa-MiniLM-L6-cos-v1",        [384, 256, 128, 64]),
    ("BAAI/bge-small-en-v1.5",           [384, 256, 128, 64]),
    ("BAAI/bge-base-en-v1.5",            [768, 512, 256, 128, 64]),
    ("intfloat/e5-small-v2",             [384, 256, 128, 64]),
]

TRAIN_CONFIG = dict(epochs=15, batch_size=16, learning_rate=2e-5, warmup_ratio=0.1, seed=42)


def model_short_name(model_id):
    return model_id.replace("/", "_").replace("-", "_")


def run_experiment(model_id, matryoshka_dims, dry_run=False, epochs=None):
    safe_name = model_id.replace("/", "-")
    dims_str = " ".join(str(d) for d in matryoshka_dims)

    cfg = TRAIN_CONFIG.copy()
    if epochs:
        cfg["epochs"] = epochs

    cmd = [
        "python3", f"{BASE_DIR}/finetune_cli.py",
        "--dataset", DATASET,
        "--model", model_id,
        "--epochs", str(cfg["epochs"]),
        "--batch-size", str(cfg["batch_size"]),
        "--learning-rate", str(cfg["learning_rate"]),
        "--warmup-ratio", str(cfg["warmup_ratio"]),
        "--seed", str(cfg["seed"]),
        "--output-dir", OUTPUT_DIR,
        "--model-name", f"exp-{safe_name}",
        "--eval-dataset", EVAL_DATASET,
        "--matryoshka",
        "--matryoshka-dims", *dims_str.split(),
        "--save-best",
        "--max-checkpoints", "1",
    ]

    print(f"\n{'='*70}")
    print(f"  MODEL: {model_id}")
    print(f"  Dims:  {matryoshka_dims}")
    print(f"  Cmd:   {' '.join(cmd)}")
    print(f"{'='*70}\n")

    if dry_run:
        print("  [DRY RUN — skipping execution]")
        return None

    result = subprocess.run(cmd, capture_output=False, text=True)
    if result.returncode != 0:
        print(f"  ERROR: exit code {result.returncode}")
    return result.returncode


def collect_results():
    """Scan all model dirs for training_metrics.json and summarize NDCG@10."""
    results = []
    pattern = f"{OUTPUT_DIR}/exp-**/training_metrics.json"
    for path in sorted(glob.glob(pattern, recursive=True)):
        with open(path) as f:
            data = json.load(f)

        stats = data.get("statistics", {})
        metric_name = data.get("metric_name", "Loss")
        model_dir = os.path.basename(os.path.dirname(path))

        # Read training config for model name
        config_path = os.path.join(os.path.dirname(path), "training_config.json")
        model_id = model_dir
        if os.path.exists(config_path):
            with open(config_path) as f:
                cfg = json.load(f)
            model_id = cfg.get("model", model_dir)

        results.append({
            "model": model_id,
            "metric": metric_name,
            "initial": stats.get("initial", stats.get("initial_loss", "?")),
            "final": stats.get("final", stats.get("final_loss", "?")),
            "best": stats.get("best", stats.get("min_loss", "?")),
            "improvement_pct": stats.get("improvement_percent", "?"),
            "higher_is_better": stats.get("higher_is_better", False),
            "dir": model_dir,
        })

    return results


def print_results_table(results):
    if not results:
        print("No results found.")
        return

    print(f"\n{'='*90}")
    print(f"  FINE-TUNING RESULTS SUMMARY")
    print(f"{'='*90}")
    print(f"{'Model':<42} {'Metric':<10} {'Initial':>8} {'Final':>8} {'Best':>8} {'Improve%':>10}")
    print(f"{'-'*90}")

    for r in sorted(results, key=lambda x: (
        -(x["best"] if isinstance(x["best"], float) and x.get("higher_is_better") else 0),
        x["best"] if isinstance(x["best"], float) and not x.get("higher_is_better") else 0,
    )):
        initial = f"{r['initial']:.4f}" if isinstance(r['initial'], float) else str(r['initial'])
        final   = f"{r['final']:.4f}"   if isinstance(r['final'], float) else str(r['final'])
        best    = f"{r['best']:.4f}"    if isinstance(r['best'], float) else str(r['best'])
        imp     = f"{r['improvement_pct']:+.2f}%" if isinstance(r['improvement_pct'], float) else str(r['improvement_pct'])
        print(f"{r['model']:<42} {r['metric']:<10} {initial:>8} {final:>8} {best:>8} {imp:>10}")

    print(f"{'='*90}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running")
    parser.add_argument("--results-only", action="store_true", help="Just print collected results")
    parser.add_argument("--models", nargs="+", default=None, help="Run only these model IDs")
    args = parser.parse_args()

    if args.results_only:
        print_results_table(collect_results())
        return

    experiments = EXPERIMENTS
    if args.models:
        experiments = [(m, d) for m, d in EXPERIMENTS if m in args.models]
        if not experiments:
            print(f"No matching models. Available: {[m for m,_ in EXPERIMENTS]}")
            return

    print(f"\nRunning {len(experiments)} fine-tuning experiment(s)...")
    print(f"Dataset:      {DATASET}")
    print(f"Eval dataset: {EVAL_DATASET}")
    print(f"Output dir:   {OUTPUT_DIR}")
    print(f"Epochs:       {args.epochs or TRAIN_CONFIG['epochs']}")

    failed = []
    for model_id, dims in experiments:
        code = run_experiment(model_id, dims, dry_run=args.dry_run, epochs=args.epochs)
        if code is not None and code != 0:
            failed.append(model_id)

    if not args.dry_run:
        print_results_table(collect_results())

    if failed:
        print(f"\nFailed models: {failed}")


if __name__ == "__main__":
    main()
