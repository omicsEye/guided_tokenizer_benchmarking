#!/usr/bin/env python
"""Materialize one dataset config YAML per GUE subtask in GUE_TASKS
(src/data/benchmark_tasks.py) under configs/datasets/gue/. Run once after
downloading GUE — avoids hand-writing ~29 near-identical config files.

Usage:
    python benchmarking/scripts/generate_gue_dataset_configs.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from src.data.benchmark_tasks import GUE_TASKS, gue_dataset_config_dict

GUE_ROOT = "/data/gt_benchmarks/gue/GUE"
OUT_DIR = Path(__file__).resolve().parents[1] / "configs" / "datasets" / "gue"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    for subtask, num_classes in GUE_TASKS.items():
        cfg = gue_dataset_config_dict(subtask, num_classes, GUE_ROOT)
        path = OUT_DIR / f"{cfg['name']}.yaml"
        with open(path, "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        written.append(path)
    print(f"Wrote {len(written)} GUE dataset configs to {OUT_DIR}")


if __name__ == "__main__":
    main()
