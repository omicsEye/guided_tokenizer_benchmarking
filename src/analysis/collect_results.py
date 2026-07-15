"""Aggregate all per-experiment result CSVs into summary tables.

Each experiment run (scripts/run_experiment.py) writes one row per metric
to `{output_dir}/results.csv` with the required schema:
task, model, tokenization, seed, metric_name, metric_value,
train_time_s, inference_time_s, gpu_memory_mb.

This script walks `benchmarking/results/`, concatenates every `results.csv`,
and produces mean +/- std summary tables grouped by (task, model, tokenization).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = [
    "task", "model", "tokenization", "seed", "metric_name", "metric_value",
    "train_time_s", "inference_time_s", "gpu_memory_mb",
]


def collect_all_results(results_root: str | Path) -> pd.DataFrame:
    results_root = Path(results_root)
    frames = []
    for csv_path in results_root.glob("*/seed_*/results.csv"):
        df = pd.read_csv(csv_path)
        missing = set(REQUIRED_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"{csv_path} missing required columns: {missing}")
        df["experiment_id"] = csv_path.parent.parent.name
        df["source_path"] = str(csv_path)
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Mean +/- std across seeds, per (task, model, tokenization, metric_name)."""
    if df.empty:
        return df
    grouped = df.groupby(["task", "model", "tokenization", "metric_name"])["metric_value"]
    summary = grouped.agg(["mean", "std", "count"]).reset_index()
    summary = summary.rename(columns={"mean": "metric_mean", "std": "metric_std", "count": "num_seeds"})
    return summary


def summarize_overhead(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    dedup = df.drop_duplicates(subset=["task", "model", "tokenization", "seed"])
    grouped = dedup.groupby(["task", "model", "tokenization"])[
        ["train_time_s", "inference_time_s", "gpu_memory_mb"]
    ]
    return grouped.mean().reset_index()


def main():
    parser = argparse.ArgumentParser(description="Aggregate benchmarking results into summary tables")
    parser.add_argument("--results-root", default="benchmarking/results")
    parser.add_argument("--out-dir", default="benchmarking/results/summary")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = collect_all_results(args.results_root)
    raw.to_csv(out_dir / "all_results_raw.csv", index=False)

    metrics_summary = summarize(raw)
    metrics_summary.to_csv(out_dir / "metrics_summary.csv", index=False)

    overhead_summary = summarize_overhead(raw)
    overhead_summary.to_csv(out_dir / "overhead_summary.csv", index=False)

    print(f"Collected {len(raw)} rows from {raw['experiment_id'].nunique() if not raw.empty else 0} experiments")
    print(f"Wrote: {out_dir/'all_results_raw.csv'}, {out_dir/'metrics_summary.csv'}, {out_dir/'overhead_summary.csv'}")


if __name__ == "__main__":
    main()
