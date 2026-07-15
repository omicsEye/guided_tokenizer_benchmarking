#!/usr/bin/env python
"""Run a single experiment end-to-end from a config file.

Usage:
    python benchmarking/scripts/run_experiment.py --config path/to/experiment.yaml

Steps: load config -> load dataset -> resolve/precompute motifs for the
tokenization strategy -> build tokenizer+model -> tokenize dataset -> train
-> evaluate -> write results.csv + motif coverage (if applicable).

Must be run inside the conda env named in the experiment's model config
(see scripts/launch.sh, which handles env activation).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MOTIFS_ROOT = "benchmarking/results/motifs"

import pandas as pd

from src.analysis.motif_coverage import corpus_coverage, motif_preservation_rate
from src.config_schema import ExperimentConfig
from src.data.loader import load_task_dataset
from src.data.preprocessing import preprocess_dataset
from src.models.classifier import tokenize_dataset
from src.models.model_loader import load_for_experiment
from src.tokenization.freq_tokens import select_frequency_tokens
from src.tokenization.kmer_extraction import guided_token_list, multi_k_class_specific_kmers
from src.tokenization.random_tokens import matched_random_tokens
from src.tokenization.weighted_tokens import score_corpus, select_weighted_tokens, zero_shot_embedding_norm_scores
from src.training.trainer import run_training


def resolve_motifs(cfg: ExperimentConfig, train_sequences: list[str], train_labels: list[int]) -> list[str] | None:
    """Load precomputed motifs if `motifs_path` is set (the expected path for
    real runs, since k-mer extraction is a slow offline step — see
    scripts/run_sweep.py's preprocessing phase); otherwise compute on the fly
    (fine for quick tests on small datasets)."""
    tok_cfg = cfg.tokenization
    if tok_cfg.motifs_path:
        with open(tok_cfg.motifs_path) as f:
            return [line.strip() for line in f if line.strip()]

    strategy = tok_cfg.strategy
    if strategy == "bpe_vanilla" or strategy in ("kmer", "snr"):
        return None

    if strategy in ("gt_guided", "gt_random_init"):
        df = multi_k_class_specific_kmers(train_sequences, train_labels, k_values=[tok_cfg.kmer_k])
        return guided_token_list(df, max_tokens=tok_cfg.num_tokens)

    if strategy == "freq_tokens":
        return select_frequency_tokens(train_sequences, k=tok_cfg.kmer_k, top_n=tok_cfg.num_tokens or 100)

    if strategy == "random_tokens":
        # Prefer the precomputed guided-token file (same one gt_guided trains
        # against) to derive the length distribution to match. The on-the-fly
        # class-specific extraction below (max_other_ratio=0.0, a hard
        # presence/absence rule) can legitimately find zero qualifying k-mers
        # on large, weakly class-separated datasets (e.g. cds_vs_noncds at
        # 67.5k sequences / 2 classes / k=6 — every 6-mer occurs in both
        # classes), which previously made random_tokens crash on those tasks.
        guided_path = Path(MOTIFS_ROOT) / f"{cfg.dataset.name}_guided.txt"
        if guided_path.exists():
            with open(guided_path) as f:
                gt_tokens = [line.strip() for line in f if line.strip()]
        else:
            df = multi_k_class_specific_kmers(train_sequences, train_labels, k_values=[tok_cfg.kmer_k])
            gt_tokens = guided_token_list(df, max_tokens=tok_cfg.num_tokens)
        return matched_random_tokens(gt_tokens, existing_vocab=set(), seed=cfg.training.seed)

    if strategy in ("gt_weighted", "gt_combined"):
        raise ValueError(
            f"strategy={strategy} requires a precomputed motifs_path (weighted-token "
            "selection needs a loaded model for gradient/embedding scoring — run "
            "scripts/precompute_weighted_tokens.py first and point motifs_path at its output)"
        )

    raise ValueError(f"Unknown strategy: {strategy}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    output_dir = cfg.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg.to_yaml(output_dir / "resolved_config.yaml")

    if cfg.use_wandb:
        import wandb
        wandb.init(project=cfg.wandb_project, name=cfg.experiment_id, config=cfg.to_dict())

    ds = load_task_dataset(cfg.dataset)
    ds = preprocess_dataset(ds)

    train_sequences = ds["train"]["sequence"]
    train_labels = ds["train"]["label"]

    motifs = resolve_motifs(cfg, train_sequences, train_labels)
    loaded = load_for_experiment(cfg, motifs=motifs)

    tokenization_start = time.time()
    tokenized_ds = tokenize_dataset(ds, loaded.tokenizer, cfg.model.max_length)
    tokenization_time_s = time.time() - tokenization_start

    num_parameters = sum(p.numel() for p in loaded.model.parameters())

    results, trainer = run_training(cfg, loaded.model, loaded.tokenizer, tokenized_ds)
    results["tokenization_time_s"] = tokenization_time_s
    results["num_parameters"] = num_parameters

    coverage = {}
    if loaded.motifs:
        coverage = corpus_coverage(train_sequences, loaded.tokenizer, loaded.motifs)
        coverage.update(motif_preservation_rate(loaded.motifs, train_sequences, loaded.tokenizer))
        with open(output_dir / "motif_coverage.json", "w") as f:
            json.dump(coverage, f, indent=2)

    rows = []
    for metric_name in ("test_accuracy", "test_f1_macro", "test_mcc", "test_precision_macro", "test_recall_macro"):
        if metric_name not in results:
            continue
        rows.append({
            "task": cfg.dataset.name,
            "model": cfg.model.name,
            "tokenization": cfg.tokenization.strategy,
            "seed": cfg.training.seed,
            "metric_name": metric_name.replace("test_", ""),
            "metric_value": results[metric_name],
            "train_time_s": results.get("train_time_s"),
            "inference_time_s": results.get("inference_time_s"),
            "gpu_memory_mb": results.get("gpu_memory_mb"),
            "tokenization_time_s": results.get("tokenization_time_s"),
            "num_parameters": results.get("num_parameters"),
        })
    results_df = pd.DataFrame(rows)
    results_df.to_csv(output_dir / "results.csv", index=False)
    with open(output_dir / "raw_metrics.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    trainer.save_model(str(output_dir / "checkpoint"))
    loaded.tokenizer.save_pretrained(str(output_dir / "checkpoint"))

    print(f"Wrote results to {output_dir}")
    if cfg.use_wandb:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main()
