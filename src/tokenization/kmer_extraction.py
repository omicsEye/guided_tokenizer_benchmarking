"""Class-specific unique k-mer extraction (the "guided tokens" selection step).

This is a from-scratch reimplementation, informed by (but not copying) the
legacy KMC-based pipeline in scripts/kmer_extraction/: a k-mer is
class-specific if it occurs at least `min_count` times in the target class
and does not occur (or occurs below `max_other_ratio` of the in-class rate)
in any other class. Pure Python/Counter based — CPU-bound, meant to run as
an offline preprocessing step (hours for large corpora), matching the
6-24h budget noted for this step.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterable

import pandas as pd


def extract_kmers(sequence: str, k: int) -> list[str]:
    seq = sequence.upper()
    return [seq[i : i + k] for i in range(len(seq) - k + 1)]


def count_kmers_per_class(
    sequences: Iterable[str], labels: Iterable[int], k: int
) -> dict[int, Counter]:
    """One Counter per class label, counting occurrences of every k-mer."""
    counts: dict[int, Counter] = defaultdict(Counter)
    for seq, label in zip(sequences, labels):
        counts[label].update(extract_kmers(seq, k))
    return counts


def select_class_specific_kmers(
    sequences: Iterable[str],
    labels: Iterable[int],
    k: int = 6,
    min_count: int = 2,
    max_other_ratio: float = 0.0,
    top_n_per_class: int = 100,
) -> pd.DataFrame:
    """Select class-specific ("guided") k-mers.

    A k-mer qualifies for class C if:
      - count_in_C >= min_count, AND
      - max(count_in_other_classes) <= max_other_ratio * count_in_C

    `max_other_ratio=0.0` reproduces the legacy hard presence/absence rule
    (k-mer must not appear at all in any other class). Set >0 for a soft
    frequency-ratio rule (e.g. 0.5 admits a k-mer as long as other classes
    have at most half its in-class count).

    Returns a DataFrame with columns [kmer, class, freq, kmer_length],
    top `top_n_per_class` per class ranked by in-class frequency, matching
    the legacy top-N-per-class convention.
    """
    per_class_counts = count_kmers_per_class(sequences, labels, k)
    classes = list(per_class_counts.keys())

    rows = []
    for c in classes:
        others_max: Counter = Counter()
        for other in classes:
            if other == c:
                continue
            for kmer, cnt in per_class_counts[other].items():
                if cnt > others_max[kmer]:
                    others_max[kmer] = cnt
        for kmer, cnt in per_class_counts[c].items():
            if cnt < min_count:
                continue
            if others_max[kmer] > max_other_ratio * cnt:
                continue
            rows.append({"kmer": kmer, "class": c, "freq": cnt, "kmer_length": k})

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values("freq", ascending=False).groupby("class", as_index=False, group_keys=False).head(top_n_per_class)
    return df.sort_values(["class", "freq"], ascending=[True, False]).reset_index(drop=True)


def multi_k_class_specific_kmers(
    sequences: Iterable[str],
    labels: Iterable[int],
    k_values: Iterable[int] = range(4, 9),
    **kwargs,
) -> pd.DataFrame:
    """Sweep several k values and concatenate results (legacy pipeline swept k=3..25)."""
    sequences = list(sequences)
    labels = list(labels)
    frames = [select_class_specific_kmers(sequences, labels, k=k, **kwargs) for k in k_values]
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def guided_token_list(df: pd.DataFrame, max_tokens: int | None = None) -> list[str]:
    """Flatten a per-class k-mer table into a deduplicated motif list ready
    for vocabulary expansion, sorted by frequency descending."""
    if df.empty:
        return []
    dedup = df.sort_values("freq", ascending=False).drop_duplicates("kmer")
    kmers = dedup["kmer"].str.lower().tolist()
    return kmers[:max_tokens] if max_tokens else kmers
