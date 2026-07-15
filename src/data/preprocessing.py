"""Sequence-level preprocessing shared across all tasks."""
from __future__ import annotations

from datasets import DatasetDict

VALID_BASES = set("ACGTN")


def clean_sequence(seq: str, replace_char: str = "N") -> str:
    seq = seq.upper()
    return "".join(c if c in VALID_BASES else replace_char for c in seq)


def preprocess_dataset(ds: DatasetDict, uppercase: bool = True) -> DatasetDict:
    def _clean(batch):
        batch["sequence"] = [clean_sequence(s) if uppercase else s for s in batch["sequence"]]
        return batch

    return ds.map(_clean, batched=True, desc="cleaning sequences")


def random_length_crop(seq: str, min_length: int, max_length: int, rng) -> str:
    """Sample a random contiguous sub-read, matching the 16S 'rand-length'
    training scheme (variable-length amplicon reads)."""
    if len(seq) <= min_length:
        return seq
    read_length = rng.randint(min_length, min(max_length, len(seq)))
    start = rng.randint(0, len(seq) - read_length)
    return seq[start : start + read_length]
