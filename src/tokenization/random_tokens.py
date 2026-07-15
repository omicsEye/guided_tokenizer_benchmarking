"""Random-token ablation baseline: same count and length distribution as
the GT-selected tokens, matched but content-agnostic. This isolates whether
GT's gains come from *which* k-mers are added or just from *having more
vocabulary capacity*."""
from __future__ import annotations

import random

BASES = "ACGT"


def sample_random_tokens(
    length_distribution: list[int],
    existing_vocab: set[str],
    seed: int = 0,
) -> list[str]:
    """Generate one random k-mer per entry in `length_distribution`
    (so both the count and the length histogram match the GT token set
    being controlled against), skipping collisions with `existing_vocab`
    and with each other."""
    rng = random.Random(seed)
    seen = set(existing_vocab)
    tokens = []
    for length in length_distribution:
        for _ in range(1000):  # bounded retry to avoid infinite loop on collision
            candidate = "".join(rng.choice(BASES) for _ in range(length))
            if candidate not in seen:
                seen.add(candidate)
                tokens.append(candidate)
                break
    return tokens


def matched_random_tokens(gt_tokens: list[str], existing_vocab: set[str], seed: int = 0) -> list[str]:
    """Convenience wrapper: derive the length distribution directly from a
    GT token list so count and length distribution match exactly."""
    lengths = [len(t) for t in gt_tokens]
    return sample_random_tokens(lengths, existing_vocab, seed=seed)
