#!/usr/bin/env python
"""Convert a task's training split into per-class FASTA files for KMC.

Unified interface across GUE, GBM, resLens (and eventually 16S/local)
datasets: reads via src.data.loader.load_task_dataset (same loader the
training pipeline uses, so k-mer extraction sees exactly the same
sequences/labels as training will), groups the TRAIN split by class label
(k-mer extraction must not see val/test — would leak label info into the
tokenizer), and writes one FASTA file per class.

Output layout:
    /data/gt_benchmarks/<task_name>/fasta/<sanitized_class_label>.fasta
    /data/gt_benchmarks/<task_name>/fasta/class_manifest.tsv   (label -> sanitized name -> count -> len stats)

Usage:
    python benchmarking/scripts/prepare_fasta.py --dataset-config benchmarking/configs/datasets/cds_vs_noncds.yaml
"""
from __future__ import annotations

import argparse
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config_schema import load_dataset_config
from src.data.loader import load_task_dataset
from src.data.preprocessing import preprocess_dataset

DATA_ROOT = Path("/data/gt_benchmarks")


def sanitize_class_name(label) -> str:
    """Filesystem-safe class name: string labels get spaces/slashes
    collapsed to underscores; numeric labels are stringified as-is."""
    name = str(label)
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    return name.strip("_") or "unknown"


def write_fasta(sequences: list[str], out_path: Path, prefix: str) -> None:
    with open(out_path, "w") as f:
        for i, seq in enumerate(sequences):
            f.write(f">{prefix}_{i}\n{seq}\n")


def prepare_fasta(task_name: str, sequences: list[str], labels: list) -> dict:
    out_dir = DATA_ROOT / task_name / "fasta"
    out_dir.mkdir(parents=True, exist_ok=True)

    by_class: dict[str, list[str]] = defaultdict(list)
    for seq, label in zip(sequences, labels):
        by_class[sanitize_class_name(label)].append(seq)

    manifest_rows = []
    for class_name, seqs in sorted(by_class.items()):
        fasta_path = out_dir / f"{class_name}.fasta"
        write_fasta(seqs, fasta_path, prefix=class_name)
        lengths = [len(s) for s in seqs]
        manifest_rows.append({
            "class": class_name,
            "num_sequences": len(seqs),
            "min_len": min(lengths),
            "max_len": max(lengths),
            "mean_len": round(statistics.mean(lengths), 1),
        })

    manifest_path = out_dir / "class_manifest.tsv"
    with open(manifest_path, "w") as f:
        f.write("class\tnum_sequences\tmin_len\tmax_len\tmean_len\n")
        for row in manifest_rows:
            f.write(f"{row['class']}\t{row['num_sequences']}\t{row['min_len']}\t{row['max_len']}\t{row['mean_len']}\n")

    return {"out_dir": str(out_dir), "num_classes": len(manifest_rows), "manifest": manifest_rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-config", required=True)
    parser.add_argument("--task-name", default=None, help="override output dir name (default: dataset config's `name`)")
    parser.add_argument("--split", default="train", choices=["train", "validation", "test"])
    args = parser.parse_args()

    dataset_cfg = load_dataset_config(args.dataset_config)
    task_name = args.task_name or dataset_cfg.name

    print(f"Loading {dataset_cfg.name} ({dataset_cfg.source}: {dataset_cfg.path})...")
    ds = preprocess_dataset(load_task_dataset(dataset_cfg))
    split = ds[args.split]
    sequences, labels = split["sequence"], split["label"]
    print(f"  {len(sequences)} sequences in '{args.split}' split")

    result = prepare_fasta(task_name, sequences, labels)

    print(f"Wrote {result['num_classes']} per-class FASTA files to {result['out_dir']}")
    for row in result["manifest"]:
        print(f"  {row['class']:>30s}: n={row['num_sequences']:>7d}  len[min/mean/max]={row['min_len']}/{row['mean_len']}/{row['max_len']}")


if __name__ == "__main__":
    main()
