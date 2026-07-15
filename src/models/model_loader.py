"""Loads any of the four model families behind a single interface.

Each model runs in its own conda env (see launch.sh) so this module never
imports environment-specific packages at module scope beyond
transformers/torch, which are common to all envs.
"""
from __future__ import annotations

from dataclasses import dataclass

from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from src.config_schema import ExperimentConfig
from src.models.ntv3_classifier import build_ntv3_classifier
from src.tokenization.gt_wrapper import build_baseline_tokenizer_and_model, build_gt_tokenizer_and_model


@dataclass
class LoadedModel:
    tokenizer: PreTrainedTokenizerBase
    model: PreTrainedModel
    num_tokens_added: int = 0
    motifs: list[str] | None = None


def load_for_experiment(cfg: ExperimentConfig, motifs: list[str] | None = None) -> LoadedModel:
    """Dispatch on `cfg.tokenization.strategy`. `motifs` must be precomputed
    upstream (via run_experiment.py's preprocessing step) for every
    strategy except bpe_vanilla/kmer/snr."""
    strategy = cfg.tokenization.strategy
    model_name = cfg.model.hf_path
    num_labels = cfg.dataset.num_classes

    if strategy == "bpe_vanilla":
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_labels, trust_remote_code=True
        )
        return LoadedModel(tokenizer=tokenizer, model=model)

    if strategy in ("gt_guided", "gt_weighted", "gt_combined", "gt_random_init"):
        assert motifs, f"strategy={strategy} requires precomputed motifs"
        init_method = "random" if strategy == "gt_random_init" else cfg.tokenization.init_method
        result = build_gt_tokenizer_and_model(model_name, motifs, num_labels, init_method=init_method)
        return LoadedModel(
            tokenizer=result.tokenizer, model=result.model,
            num_tokens_added=result.num_tokens_added, motifs=result.motifs,
        )

    if strategy in ("random_tokens", "freq_tokens"):
        assert motifs, f"strategy={strategy} requires precomputed token list"
        tokenizer, model, added = build_baseline_tokenizer_and_model(
            model_name, motifs, num_labels, init_method=cfg.tokenization.init_method
        )
        return LoadedModel(tokenizer=tokenizer, model=model, num_tokens_added=added, motifs=motifs)

    if strategy in ("kmer", "snr"):
        # Non-BPE baselines (Nucleotide Transformer v2 k-mer / v3 SNR
        # tokenizers) — these ship their own tokenizer with the checkpoint,
        # no vocabulary expansion is applicable.
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if cfg.model.architecture == "snr":
            # NTv3 checkpoints only register an AutoModelForMaskedLM remote
            # class (no classification head shipped), unlike NTv2's
            # ESM-based checkpoints — build one ourselves.
            model = build_ntv3_classifier(model_name, num_labels)
        else:
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name, num_labels=num_labels, trust_remote_code=True
            )
        return LoadedModel(tokenizer=tokenizer, model=model)

    raise ValueError(f"Unknown tokenization strategy: {strategy}")
