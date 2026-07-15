"""Frequency-token ablation baseline: most frequent k-mers in the training
corpus, NOT class-specific (i.e. same corpus, no label information) — the
control for "does class-awareness matter, or does any high-frequency
vocabulary addition help."""
from __future__ import annotations

from collections import Counter
from typing import Iterable

from src.tokenization.kmer_extraction import extract_kmers


def select_frequency_tokens(
    sequences: Iterable[str],
    k: int = 6,
    top_n: int = 100,
    min_frequency: int = 10,
) -> list[str]:
    counts: Counter = Counter()
    for seq in sequences:
        counts.update(extract_kmers(seq, k))
    filtered = {kmer: c for kmer, c in counts.items() if c >= min_frequency}
    ranked = sorted(filtered.items(), key=lambda kv: kv[1], reverse=True)
    return [kmer.lower() for kmer, _ in ranked[:top_n]]
