#!/usr/bin/env python
"""Expand configs/sweep.yaml into a flat list of (config_path, conda_env, gpu)
job specs for launch.sh to consume. This script does NOT run training itself
(training must run inside a specific conda env per-model) — it only resolves
the sweep into concrete experiment config files on disk and prints a job
manifest that launch.sh reads.

sweep.yaml format:
    experiments:
      - configs/experiments/main/seqlens_bpe_reslens_short_seed0.yaml
      - configs/experiments/main/seqlens_gt_reslens_short_seed0.yaml
      ...

Usage:
    python benchmarking/scripts/run_sweep.py --sweep configs/sweep.yaml --manifest-out /tmp/jobs.tsv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from src.config_schema import ExperimentConfig, load_model_config


def build_manifest(sweep_path: str) -> list[tuple[str, str]]:
    """Returns list of (experiment_config_path, conda_env)."""
    with open(sweep_path) as f:
        sweep = yaml.safe_load(f)

    jobs = []
    for exp_path in sweep["experiments"]:
        cfg = ExperimentConfig.from_yaml(exp_path)
        jobs.append((str(exp_path), cfg.model.conda_env))
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", required=True)
    parser.add_argument("--manifest-out", required=True)
    parser.add_argument("--filter-env", default=None, help="only include jobs for this conda env")
    args = parser.parse_args()

    jobs = build_manifest(args.sweep)
    if args.filter_env:
        jobs = [j for j in jobs if j[1] == args.filter_env]

    # Group by env so launch.sh can process one env block at a time,
    # minimizing conda activate/deactivate overhead (per the execution
    # strategy: run all mgx_seqlens jobs, then all mgx_dnabert, etc).
    jobs.sort(key=lambda j: j[1])

    with open(args.manifest_out, "w") as f:
        for config_path, env in jobs:
            f.write(f"{config_path}\t{env}\n")

    envs = sorted({env for _, env in jobs})
    print(f"Wrote {len(jobs)} jobs across envs {envs} to {args.manifest_out}")


if __name__ == "__main__":
    main()
