#!/usr/bin/env python
"""Materialize the full experiment matrix (main benchmarking + ablation +
GT-variant comparison) as concrete experiment config YAML files, and write
a sweep.yaml listing all of them. Hand-writing hundreds of configs isn't
practical, so this generator is the source of truth for the experiment
grid described in the paper plan; edit the constants below to change scope.

Usage:
    python benchmarking/scripts/generate_sweep_configs.py --out-root configs/experiments/generated
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from src.config_schema import DatasetConfig, ExperimentConfig, ModelConfig, TokenizationConfig, TrainingConfig
from src.data.benchmark_tasks import GUE_TASKS, gue_dataset_config_dict

SEEDS = [0, 1, 2, 3, 4]           # main benchmarking + ablation
GT_VARIANT_SEEDS = [0]            # gt_variants: single-seed, supplementary material only

MODELS = {
    "seqLens_89M": ModelConfig(name="seqLens_89M", hf_path="omicseye/seqLens_4096_512_89M-at-base-multi", conda_env="mgx_seqlens"),
    "DNABERT2_117M": ModelConfig(name="DNABERT2_117M", hf_path="zhihan1996/DNABERT-2-117M", conda_env="mgx_dnabert"),
    "NTv2": ModelConfig(name="NTv2", hf_path="InstaDeepAI/nucleotide-transformer-v2-100m-multi-species", conda_env="mgx_ntv2", architecture="kmer"),
    "NTv3": ModelConfig(name="NTv3", hf_path="InstaDeepAI/NTv3_100M_pre", conda_env="mgx_nt", architecture="snr"),
}

# model -> tokenization strategies to run for the MAIN benchmark (task 1).
MAIN_STRATEGIES = {
    "seqLens_89M": ["bpe_vanilla", "gt_guided"],
    "DNABERT2_117M": ["bpe_vanilla", "gt_guided"],
    "NTv2": ["kmer"],
    "NTv3": ["snr"],
}

# Schemas verified against the actual downloaded data (2026-07-02) — see
# configs/datasets/*.yaml for the per-field notes on what was wrong in the
# original scaffolding guesses (resLens is 13-class string labels, not
# binary; GBM repo ids carry a "Genomic_Benchmarks_" prefix).
# 16s_genus is being benchmarked on a separate instance (data lives there,
# not here) — deliberately excluded from this instance's sweep.
CUSTOM_DATASETS = {
    "reslens_amr_short": DatasetConfig(name="reslens_amr_short", source="hf", path="omicseye/short_read_data", text_column="Sequence", label_column="Class", num_classes=13),
    "reslens_amr_long": DatasetConfig(name="reslens_amr_long", source="hf", path="omicseye/long_read_data", text_column="Sequence", label_column="Class", num_classes=13),
    "cds_vs_noncds": DatasetConfig(name="cds_vs_noncds", source="gbm", path="katarinagresova/Genomic_Benchmarks_demo_coding_vs_intergenomic_seqs", text_column="seq", num_classes=2, seq_length=200),
}

ABLATION_STRATEGIES = ["bpe_vanilla", "gt_guided", "random_tokens", "freq_tokens", "gt_random_init"]
GT_VARIANT_STRATEGIES = ["gt_guided", "gt_weighted", "gt_combined"]

GUE_ROOT = "/data/gt_benchmarks/gue/GUE"

# Narrowed GUE suite: 8 representative subtasks (one per family) instead of
# all 27, to keep the sweep size manageable. Run at the same MAIN_STRATEGIES
# scope as the custom tasks (paper's main results table). Not looped into
# ABLATION_STRATEGIES/GT_VARIANT_STRATEGIES, which stay scoped to the custom
# tasks the ablation/variant studies were designed around.
NARROW_GUE_SUBTASKS = [
    "splice_reconstructed", "prom_300_notata", "virus_covid", "fungi_species_20",
    "human_tf_0", "mouse_1", "emp_H3K79me3", "emp_H3K4me1",
]
GUE_DATASETS = {
    f"gue_{subtask}": DatasetConfig(**gue_dataset_config_dict(subtask, GUE_TASKS[subtask], GUE_ROOT))
    for subtask in NARROW_GUE_SUBTASKS
}

MOTIFS_ROOT = "benchmarking/results/motifs"


def _motifs_path(dataset_name: str, strategy: str) -> str | None:
    if strategy in ("bpe_vanilla", "kmer", "snr", "random_tokens", "freq_tokens"):
        # random_tokens/freq_tokens are resolved at run time on the fly
        # (see run_experiment.resolve_motifs); no precomputed file needed.
        return None
    suffix = {"gt_guided": "guided", "gt_random_init": "guided", "gt_weighted": "weighted",
              "gt_combined": "combined"}[strategy]
    return f"{MOTIFS_ROOT}/{dataset_name}_{suffix}.txt"


def make_config(experiment_id: str, model: ModelConfig, dataset: DatasetConfig, strategy: str, seed: int) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id=f"{experiment_id}_seed{seed}",
        model=model,
        dataset=dataset,
        tokenization=TokenizationConfig(strategy=strategy, motifs_path=_motifs_path(dataset.name, strategy)),
        training=TrainingConfig(seed=seed),
    )


def generate(out_root: Path) -> list[Path]:
    written = []

    # 1. Main benchmarking: all custom + standard (GUE) tasks x all models x 5 seeds.
    # (GBM tasks beyond cds_vs_noncds are still omitted from this constant for
    # brevity — extend with a loop over GBM_TASKS the same way if needed.)
    main_dir = out_root / "main"
    main_dir.mkdir(parents=True, exist_ok=True)
    all_main_datasets = {**CUSTOM_DATASETS, **GUE_DATASETS}
    for ds_name, dataset in all_main_datasets.items():
        for model_name, strategies in MAIN_STRATEGIES.items():
            for strategy in strategies:
                for seed in SEEDS:
                    exp_id = f"main_{model_name}_{strategy}_{ds_name}"
                    cfg = make_config(exp_id, MODELS[model_name], dataset, strategy, seed)
                    path = main_dir / f"{cfg.experiment_id}.yaml"
                    cfg.to_yaml(path)
                    written.append(path)

    # 2. Ablation study: custom tasks only, seqLens_89M only, 5 strategies x 5 seeds.
    ablation_dir = out_root / "ablation"
    ablation_dir.mkdir(parents=True, exist_ok=True)
    for ds_name, dataset in CUSTOM_DATASETS.items():
        for strategy in ABLATION_STRATEGIES:
            for seed in SEEDS:
                exp_id = f"ablation_seqLens_89M_{strategy}_{ds_name}"
                cfg = make_config(exp_id, MODELS["seqLens_89M"], dataset, strategy, seed)
                path = ablation_dir / f"{cfg.experiment_id}.yaml"
                cfg.to_yaml(path)
                written.append(path)

    # 3. GT variant comparison: custom tasks only, seqLens_89M only, 3 variants,
    # single seed (supplementary material — not the paper's main results).
    variants_dir = out_root / "gt_variants"
    variants_dir.mkdir(parents=True, exist_ok=True)
    for ds_name, dataset in CUSTOM_DATASETS.items():
        for strategy in GT_VARIANT_STRATEGIES:
            for seed in GT_VARIANT_SEEDS:
                exp_id = f"gtvariant_seqLens_89M_{strategy}_{ds_name}"
                cfg = make_config(exp_id, MODELS["seqLens_89M"], dataset, strategy, seed)
                path = variants_dir / f"{cfg.experiment_id}.yaml"
                cfg.to_yaml(path)
                written.append(path)

    return written


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", default="benchmarking/configs/experiments/generated")
    parser.add_argument("--sweep-out", default="benchmarking/configs/sweep.yaml")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    written = generate(out_root)

    with open(args.sweep_out, "w") as f:
        yaml.safe_dump({"experiments": [str(p) for p in written]}, f, sort_keys=False)

    print(f"Generated {len(written)} experiment configs under {out_root}")
    print(f"Wrote sweep manifest to {args.sweep_out}")


if __name__ == "__main__":
    main()
