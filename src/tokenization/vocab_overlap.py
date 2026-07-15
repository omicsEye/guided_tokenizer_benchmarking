"""Tokenizer vocabulary overlap checks for GT candidate k-mers.

A k-mer "overlaps" a tokenizer's vocab if it exists as a single atomic
token (case-insensitive, matching the convention already used by
select_tokens.py's prioritize-mode check) — not if the tokenizer would
split it into multiple subwords.
"""
from __future__ import annotations

SEQLENS_MODEL = "omicseye/seqLens_4096_512_89M-at-base-multi"
DNABERT2_MODEL = "zhihan1996/DNABERT-2-117M"


def load_vocab_set(model_id: str) -> set[str]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    vocab = tokenizer.get_vocab()
    cleaned = set()
    for tok in vocab:
        cleaned.add(tok.lower())
        cleaned.add(tok.replace("##", "").replace("Ġ", "").lower())
    return cleaned


def load_reference_vocabs() -> dict[str, set[str]]:
    return {
        "seqlens": load_vocab_set(SEQLENS_MODEL),
        "dnabert2": load_vocab_set(DNABERT2_MODEL),
    }


def in_vocab(kmer: str, vocab: set[str]) -> bool:
    return kmer.lower() in vocab
