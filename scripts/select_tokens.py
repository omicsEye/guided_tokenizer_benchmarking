#!/usr/bin/env python
"""Select final GT token lists from KMC's class-specific unique k-mer TSV
(kmer, class, k, count), for the two non-gradient GT modes:

  augment mode: top-N unique k-mers per class, ranked by in-class
    frequency. This is the token set that gets literally added to the
    tokenizer vocabulary (src/tokenization/vocab_expansion.py).

  prioritize mode: of those same unique k-mers, keep only the ones that
    ALREADY exist as tokens somewhere in the base BPE vocabulary (as a
    whole token, or as an exact match after stripping the tokenizer's
    subword continuation marker). These aren't new vocabulary entries —
    they're candidates for "prioritizing" existing tokens that happen to
    be class-discriminative (e.g. for a longest-match/attention-weighting
    scheme), so the pipeline downstream differs, but the source
    frequency-ranking is identical to augment mode.

The gradient-attribution ("weighted") mode is intentionally NOT handled
here — it needs GPU + a loaded model (see precompute_weighted_tokens.py),
deferred until GPUs free up.

Usage:
    python benchmarking/scripts/select_tokens.py \
        --unique-kmers-tsv /data/gt_benchmarks/cds_vs_noncds/kmers/unique_kmers.tsv \
        --mode augment prioritize \
        --top-n 100 \
        --tokenizer omicseye/seqLens_4096_512_89M-at-base-multi \
        --out-dir /data/gt_benchmarks/cds_vs_noncds/tokens
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


def top_n_per_class(df: pd.DataFrame, top_n: int) -> pd.DataFrame:
    return (
        df.sort_values("count", ascending=False)
        .groupby("class", as_index=False, group_keys=False)
        .head(top_n)
        .sort_values(["class", "count"], ascending=[True, False])
        .reset_index(drop=True)
    )


def load_vocab_set(tokenizer_name: str) -> set[str]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    vocab = tokenizer.get_vocab()
    cleaned = set()
    for tok in vocab:
        cleaned.add(tok.lower())
        cleaned.add(tok.replace("##", "").replace("Ġ", "").lower())
    return cleaned


def select_augment(df: pd.DataFrame, top_n: int) -> pd.DataFrame:
    selected = top_n_per_class(df, top_n).copy()
    selected["mode"] = "augment"
    return selected


def select_prioritize(df: pd.DataFrame, top_n: int, vocab: set[str]) -> pd.DataFrame:
    overlap = df[df["kmer"].str.lower().isin(vocab)]
    selected = top_n_per_class(overlap, top_n).copy()
    selected["mode"] = "prioritize"
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--unique-kmers-tsv", required=True)
    parser.add_argument("--mode", nargs="+", choices=["augment", "prioritize"], default=["augment"])
    parser.add_argument("--top-n", type=int, default=100)
    parser.add_argument("--tokenizer", default=None, help="required for --mode prioritize (HF tokenizer id/path)")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.unique_kmers_tsv, sep="\t")
    if df.empty:
        sys.exit(f"{args.unique_kmers_tsv} is empty — nothing to select from")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    if "augment" in args.mode:
        aug = select_augment(df, args.top_n)
        results.append(aug)
        aug.to_csv(out_dir / "augment_tokens.tsv", sep="\t", index=False)
        aug["kmer"].str.lower().drop_duplicates().to_csv(out_dir / "augment_tokens.txt", index=False, header=False)
        print(f"augment: {len(aug)} tokens ({aug['kmer'].nunique()} unique) -> {out_dir/'augment_tokens.tsv'}")

    if "prioritize" in args.mode:
        if not args.tokenizer:
            sys.exit("--tokenizer is required for --mode prioritize")
        vocab = load_vocab_set(args.tokenizer)
        print(f"Loaded {len(vocab)} vocab entries (lowercased, subword-marker-stripped) from {args.tokenizer}")
        pri = select_prioritize(df, args.top_n, vocab)
        results.append(pri)
        pri.to_csv(out_dir / "prioritize_tokens.tsv", sep="\t", index=False)
        pri["kmer"].str.lower().drop_duplicates().to_csv(out_dir / "prioritize_tokens.txt", index=False, header=False)
        print(f"prioritize: {len(pri)} tokens ({pri['kmer'].nunique()} unique, "
              f"out of {len(df)} candidate unique k-mers) -> {out_dir/'prioritize_tokens.tsv'}")
        if pri.empty:
            print("  NOTE: 0 overlap between unique k-mers and base vocab is expected for k values "
                  "larger than the tokenizer's max subword length, or for a tokenizer with a small vocab.")


if __name__ == "__main__":
    main()
