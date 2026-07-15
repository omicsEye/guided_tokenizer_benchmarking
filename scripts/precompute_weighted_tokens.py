#!/usr/bin/env python
"""Offline preprocessing step for the gt_weighted / gt_combined strategies:
scores every vocab token by input x gradient attribution (or zero-shot
embedding norm) over a task's training corpus, applies the Kneedle elbow
threshold, and writes a plain-text motif list — one token per line — that
downstream experiment configs point to via `tokenization.motifs_path`.

This is intentionally a separate script from run_experiment.py: it needs a
loaded model (possibly a fine-tuned checkpoint) and can be slow, so it's run
once per (model, task) and reused across seeds.

Usage:
    python benchmarking/scripts/precompute_weighted_tokens.py \
        --model-config configs/models/seqlens_89m.yaml \
        --dataset-config configs/datasets/reslens_amr_short.yaml \
        --source zero_shot --out benchmarking/results/motifs/reslens_short_weighted.txt

    # for gt_combined, also compute gt_guided motifs separately and
    # concatenate the two token lists (union, deduplicated) before writing
    # the combined motifs_path file.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config_schema import load_dataset_config, load_model_config
from src.data.loader import load_task_dataset
from src.data.preprocessing import preprocess_dataset
from src.tokenization.weighted_tokens import score_corpus, select_weighted_tokens, zero_shot_embedding_norm_scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--dataset-config", required=True)
    parser.add_argument("--checkpoint", default=None, help="fine-tuned checkpoint path; required for --source finetuned")
    parser.add_argument("--source", choices=["zero_shot", "finetuned"], default="zero_shot")
    parser.add_argument("--min-token-len", type=int, default=5)
    parser.add_argument("--max-examples", type=int, default=2000, help="cap corpus size for tractable gradient scoring")
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    model_cfg = load_model_config(args.model_config)
    dataset_cfg = load_dataset_config(args.dataset_config)

    ds = preprocess_dataset(load_task_dataset(dataset_cfg))
    sequences = ds["train"]["sequence"][: args.max_examples]
    labels = ds["train"]["label"][: args.max_examples]

    model_path = args.checkpoint if args.source == "finetuned" else model_cfg.hf_path
    if args.source == "finetuned":
        assert args.checkpoint, "--checkpoint is required for --source finetuned"
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, num_labels=dataset_cfg.num_classes, trust_remote_code=True
    )

    if args.source == "zero_shot":
        scores = zero_shot_embedding_norm_scores(model, tokenizer, min_token_len=args.min_token_len)
    else:
        scores, _freq = score_corpus(
            sequences, labels, model, tokenizer, max_length=model_cfg.max_length, use_ground_truth_labels=True
        )

    tokens = select_weighted_tokens(scores, min_token_len=args.min_token_len, max_tokens=args.max_tokens)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(tokens) + "\n")
    print(f"Wrote {len(tokens)} weighted tokens to {out_path}")


if __name__ == "__main__":
    main()
