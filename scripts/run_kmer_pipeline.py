#!/usr/bin/env python
"""Batch driver: runs prepare_fasta.py + extract_kmers_kmc.py for a list of
dataset configs. Used to queue k-mer extraction across every non-16S task
(16S is excluded — its FASTA/KMC scale, at 4,288 classes, needs a
different, budgeted approach and isn't downloaded yet).

Usage:
    python benchmarking/scripts/run_kmer_pipeline.py --dataset-configs benchmarking/configs/datasets/*.yaml benchmarking/configs/datasets/gue/*.yaml --k-min 4 --k-max 12
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent


def run(cmd: list[str]) -> None:
    print(f"$ {' '.join(cmd)}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed (exit {result.returncode}): {' '.join(cmd)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-configs", nargs="+", required=True)
    parser.add_argument("--k-min", type=int, default=4)
    parser.add_argument("--k-max", type=int, default=12)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--skip-fasta", action="store_true", help="reuse existing FASTA if already written")
    args = parser.parse_args()

    configs = sorted(set(args.dataset_configs))
    print(f"Running k-mer pipeline for {len(configs)} dataset configs")

    failures = []
    for i, cfg_path in enumerate(configs):
        cfg_name = Path(cfg_path).stem
        print(f"\n=== [{i+1}/{len(configs)}] {cfg_name} ===")
        t0 = time.time()
        try:
            if not args.skip_fasta:
                run([sys.executable, str(SCRIPT_DIR / "prepare_fasta.py"), "--dataset-config", cfg_path])
            run([
                sys.executable, str(SCRIPT_DIR / "extract_kmers_kmc.py"),
                "--task-name", cfg_name, "--k-min", str(args.k_min), "--k-max", str(args.k_max),
                "--max-workers", str(args.max_workers),
            ])
            print(f"=== {cfg_name} done in {time.time()-t0:.1f}s ===")
        except Exception as e:
            print(f"=== {cfg_name} FAILED: {e} ===", file=sys.stderr)
            failures.append((cfg_name, str(e)))

    print(f"\nDone. {len(configs) - len(failures)}/{len(configs)} succeeded.")
    if failures:
        print("Failures:")
        for name, err in failures:
            print(f"  {name}: {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
