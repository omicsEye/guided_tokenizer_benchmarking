#!/usr/bin/env python
"""Download GUE, GBM, and resLens datasets into /data/gt_benchmarks/.

16S data is NOT handled here — it's ~150GB and lives on a university HPC;
scp/rsync it manually into /data/gt_benchmarks/16s/ (see README).

Usage:
    python benchmarking/scripts/download_data.py --targets reslens gbm gue
"""
from __future__ import annotations

import argparse
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import snapshot_download

DATA_ROOT = Path("/data/gt_benchmarks")

RESLENS_DATASETS = {
    "short_read": "omicseye/short_read_data",
    "long_read": "omicseye/long_read_data",
}

# Repo ids verified against the HF Hub directly — they carry a
# "Genomic_Benchmarks_" prefix not present in the paper's short names
# (the un-prefixed ids 404).
GBM_DATASETS = {
    "demo_coding_vs_intergenomic_seqs": "katarinagresova/Genomic_Benchmarks_demo_coding_vs_intergenomic_seqs",
    "human_nontata_promoters": "katarinagresova/Genomic_Benchmarks_human_nontata_promoters",
    "human_enhancers_ensembl": "katarinagresova/Genomic_Benchmarks_human_enhancers_ensembl",
    "human_enhancers_cohn": "katarinagresova/Genomic_Benchmarks_human_enhancers_cohn",
    "human_ocr_ensembl": "katarinagresova/Genomic_Benchmarks_human_ocr_ensembl",
}

# DNABERT-2's GUE benchmark is distributed as a single zip on the DNABERT-2
# HF repo / GitHub release rather than per-task HF datasets; point this at
# whichever mirror you have access to.
GUE_HF_REPO = "leannmlindsey/GUE"


def download_reslens():
    out = DATA_ROOT / "reslens"
    for name, hf_id in RESLENS_DATASETS.items():
        target = out / name
        target.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {hf_id} -> {target}")
        ds = load_dataset(hf_id, cache_dir=str(DATA_ROOT / "hf_cache"))
        ds.save_to_disk(str(target))


def download_gbm():
    out = DATA_ROOT / "gbm"
    for name, hf_id in GBM_DATASETS.items():
        target = out / name
        target.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {hf_id} -> {target}")
        ds = load_dataset(hf_id, cache_dir=str(DATA_ROOT / "hf_cache"))
        ds.save_to_disk(str(target))


def download_gue():
    out = DATA_ROOT / "gue"
    out.mkdir(parents=True, exist_ok=True)
    print(f"Downloading GUE benchmark from {GUE_HF_REPO} -> {out}")
    snapshot_download(repo_id=GUE_HF_REPO, repo_type="dataset", local_dir=str(out))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", nargs="+", choices=["reslens", "gbm", "gue"], default=["reslens", "gbm", "gue"])
    args = parser.parse_args()

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    if "reslens" in args.targets:
        download_reslens()
    if "gbm" in args.targets:
        download_gbm()
    if "gue" in args.targets:
        download_gue()

    print("Done. 16S data must be scp'd manually into /data/gt_benchmarks/16s/ from the university HPC.")


if __name__ == "__main__":
    main()
