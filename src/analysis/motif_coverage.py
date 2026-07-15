"""Motif coverage analysis: how much of the input is tokenized by GT-added
tokens vs standard BPE tokens, and what fraction of known motifs survive as
atomic tokens vs get fragmented."""
from __future__ import annotations

from transformers import PreTrainedTokenizerBase


def sequence_coverage(sequence: str, tokenizer: PreTrainedTokenizerBase, gt_tokens: set[str]) -> dict:
    """Fraction of the sequence's characters covered by GT tokens vs base tokens."""
    tokens = tokenizer.tokenize(sequence)
    total_chars = 0
    gt_chars = 0
    for tok in tokens:
        clean = tok.replace("##", "").replace("Ġ", "")
        total_chars += len(clean)
        if tok.lower() in gt_tokens:
            gt_chars += len(clean)
    return {
        "num_tokens": len(tokens),
        "gt_token_count": sum(1 for t in tokens if t.lower() in gt_tokens),
        "gt_char_fraction": gt_chars / total_chars if total_chars else 0.0,
    }


def corpus_coverage(sequences: list[str], tokenizer: PreTrainedTokenizerBase, gt_tokens: list[str]) -> dict:
    gt_set = {t.lower() for t in gt_tokens}
    per_seq = [sequence_coverage(s, tokenizer, gt_set) for s in sequences]
    n = len(per_seq) or 1
    return {
        "mean_gt_char_fraction": sum(d["gt_char_fraction"] for d in per_seq) / n,
        "mean_gt_token_count": sum(d["gt_token_count"] for d in per_seq) / n,
        "num_sequences": len(sequences),
    }


def motif_preservation_rate(motifs: list[str], sequences: list[str], tokenizer: PreTrainedTokenizerBase) -> dict:
    """Of all occurrences of each known motif in the corpus, what fraction
    survive as a single atomic token vs get fragmented into sub-tokens by
    the tokenizer's actual segmentation."""
    intact = 0
    fragmented = 0
    for seq in sequences:
        seq_lower = seq.lower()
        tokens = [t.lower() for t in tokenizer.tokenize(seq)]
        token_set = set(tokens)
        for motif in motifs:
            m = motif.lower()
            occurrences = seq_lower.count(m)
            if occurrences == 0:
                continue
            if m in token_set:
                intact += occurrences
            else:
                fragmented += occurrences
    total = intact + fragmented
    return {
        "intact_count": intact,
        "fragmented_count": fragmented,
        "preservation_rate": intact / total if total else 0.0,
    }
