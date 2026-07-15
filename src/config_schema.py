"""Config schema for benchmarking experiments.

An experiment config is a flat YAML file that fully specifies one run:
model + dataset + tokenization strategy + seed + hyperparameters. Every
run must be reproducible from its config file alone (plus the seed it
declares).
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Optional

import yaml

# Tokenization strategies compared in the paper. "gt_*" values select a
# specific GT token-selection variant (see src/tokenization/).
TOKENIZATION_STRATEGIES = (
    "bpe_vanilla",       # base BPE, no added tokens
    "gt_guided",         # GT: class-specific unique k-mers (best variant)
    "gt_weighted",       # GT: input x gradient attribution, elbow threshold
    "gt_combined",       # GT: union of guided + weighted
    "random_tokens",     # ablation control: random k-mers, matched count/length
    "freq_tokens",       # ablation control: globally frequent k-mers
    "gt_random_init",    # ablation: GT-selected tokens, random (not mean-subword) init
    "kmer",              # Nucleotide Transformer v2 style, non-BPE baseline
    "snr",               # Nucleotide Transformer v3 (single nucleotide), non-BPE baseline
)


@dataclasses.dataclass
class ModelConfig:
    name: str                     # short id, e.g. "seqLens_89M"
    hf_path: str                  # HF hub id or local path to base checkpoint
    conda_env: str                # conda env name to activate before running
    architecture: str = "bert"    # "bert" (BPE/BERT-style) | "kmer" | "snr"
    max_length: int = 512
    embedding_attr_path: str = "base_model.embeddings.word_embeddings"  # dotted path


@dataclasses.dataclass
class DatasetConfig:
    name: str                     # short id, e.g. "reslens_amr_short"
    source: str                   # "hf" | "local" | "gue" | "gbm"
    path: str                     # HF dataset id, or local path/dir
    text_column: str = "sequence"
    label_column: str = "label"
    num_classes: int = 2
    task_type: str = "classification"   # "classification" (multiclass covers binary too)
    seq_length: Optional[int] = None
    train_split: str = "train"
    val_split: str = "validation"
    test_split: str = "test"
    subtask: Optional[str] = None       # e.g. GUE subtask name ("prom_300_tata")


@dataclasses.dataclass
class TokenizationConfig:
    strategy: str = "bpe_vanilla"       # one of TOKENIZATION_STRATEGIES
    num_tokens: Optional[int] = None    # size of added-token set (None = use GT-selected count)
    kmer_k: int = 6                     # k for k-mer extraction / random / freq baselines
    init_method: str = "mean_subword"   # "mean_subword" | "random"
    motifs_path: Optional[str] = None   # precomputed motif list (skip extraction if set)
    elbow_curve: str = "convex"         # kneed KneeLocator params for gt_weighted
    elbow_direction: str = "decreasing"
    weighted_source: str = "finetuned"  # "finetuned" | "zero_shot" — which model's grads/embeddings to score


@dataclasses.dataclass
class TrainingConfig:
    seed: int = 42
    num_epochs: int = 10
    train_batch_size: int = 32
    eval_batch_size: int = 64
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    gradient_accumulation_steps: int = 1
    fp16: bool = True
    early_stopping_patience: int = 3
    eval_strategy: str = "epoch"
    save_strategy: str = "epoch"
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "f1_macro"


@dataclasses.dataclass
class ExperimentConfig:
    experiment_id: str                  # unique id, used as output dir name
    model: ModelConfig
    dataset: DatasetConfig
    tokenization: TokenizationConfig
    training: TrainingConfig
    output_root: str = "benchmarking/results"
    use_wandb: bool = False
    wandb_project: str = "guided-tokenizer-benchmark"
    notes: str = ""

    @property
    def output_dir(self) -> Path:
        return Path(self.output_root) / self.experiment_id / f"seed_{self.training.seed}"

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ExperimentConfig":
        d = dict(d)
        d["model"] = ModelConfig(**d["model"])
        d["dataset"] = DatasetConfig(**d["dataset"])
        d["tokenization"] = TokenizationConfig(**d.get("tokenization", {}))
        d["training"] = TrainingConfig(**d.get("training", {}))
        return cls(**d)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        with open(path) as f:
            raw = yaml.safe_load(f)
        return cls.from_dict(raw)

    def to_yaml(self, path: str | Path) -> None:
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)


def load_model_config(path: str | Path) -> ModelConfig:
    with open(path) as f:
        return ModelConfig(**yaml.safe_load(f))


def load_dataset_config(path: str | Path) -> DatasetConfig:
    with open(path) as f:
        return DatasetConfig(**yaml.safe_load(f))
