#!/usr/bin/env python
"""Offline k-mer extraction step for gt_guided / random_tokens / freq_tokens /
gt_random_init strategies. CPU-bound, 6-24h for large corpora (per-task,
reused across all seeds and across the ablation variants that share the
same base token set).

Usage:
    python benchmarking/scripts/precompute_guided_tokens.py \
        --dataset-config configs/datasets/reslens_amr_short.yaml \
        --k 6 --top-n-per-class 100 \
        --out benchmarking/results/motifs/reslens_short_guided.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config_schema import load_dataset_config
from src.data.loader import load_task_dataset
from src.data.preprocessing import preprocess_dataset
from src.tokenization.kmer_extraction import guided_token_list, multi_k_class_specific_kmers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-config", required=True)
    parser.add_argument("--k", type=int, nargs="+", default=[6])
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--max-other-ratio", type=float, default=0.0)
    parser.add_argument("--top-n-per-class", type=int, default=100)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    dataset_cfg = load_dataset_config(args.dataset_config)
    ds = preprocess_dataset(load_task_dataset(dataset_cfg))

    df = multi_k_class_specific_kmers(
        ds["train"]["sequence"], ds["train"]["label"],
        k_values=args.k, min_count=args.min_count,
        max_other_ratio=args.max_other_ratio, top_n_per_class=args.top_n_per_class,
    )
    tokens = guided_token_list(df, max_tokens=args.max_tokens)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(tokens) + "\n")
    print(f"Wrote {len(tokens)} guided tokens ({len(df)} raw kmer/class rows) to {out_path}")


if __name__ == "__main__":
    main()
