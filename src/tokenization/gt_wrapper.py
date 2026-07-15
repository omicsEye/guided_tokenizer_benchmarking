"""Thin wrapper around the `guided_tokenizer` library, adding the pieces the
library itself doesn't implement (see the exploration report this repo was
scaffolded from): class-specific k-mer selection, gradient-attribution
weighted tokens, and an ablation-friendly init/selection matrix. The library
provides: `GuidedTokenizer` (motif-aware tokenizer, longest-match-ish via
`MotifFinder`) and `augment_model` (mean-subword init).

We do NOT call `guided_tokenizer.model_utils.augment_model` directly because
of a latent bug: it detects "new tokens" via `convert_tokens_to_ids(m) is None`,
which is never true for real HF fast tokenizers (OOV returns `unk_token_id`,
an int). We reimplement the same mean-subword logic correctly in
`vocab_expansion.py` and reuse `GuidedTokenizer` only for its motif-aware
`_tokenize`/vocabulary-add behavior.
"""
from __future__ import annotations

from dataclasses import dataclass

from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedModel

from guided_tokenizer import GuidedTokenizer
from src.tokenization.vocab_expansion import (
    add_tokens_to_tokenizer,
    initialize_new_embeddings,
    new_tokens_not_in_vocab,
)


@dataclass
class GTBuildResult:
    tokenizer: GuidedTokenizer
    model: PreTrainedModel
    motifs: list[str]
    num_tokens_added: int


def build_gt_tokenizer_and_model(
    base_model_name: str,
    motifs: list[str],
    num_labels: int,
    init_method: str = "mean_subword",
    trust_remote_code: bool = True,
) -> GTBuildResult:
    """Canonical GT pipeline, matching examples/model_adaptation.py:
    1. Build a GuidedTokenizer(base_model_name, motifs) — adds motifs to vocab.
    2. Load a fresh classification model on the base (unmodified) vocab.
    3. Resize + initialize the new rows (mean-subword or random per ablation).
    """
    motifs = [m.lower() for m in motifs]
    guided_tokenizer = GuidedTokenizer(base_tokenizer_name=base_model_name, motifs=motifs)
    base_tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=trust_remote_code)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_name, num_labels=num_labels, trust_remote_code=trust_remote_code
    )

    new_tokens = new_tokens_not_in_vocab(base_tokenizer, motifs)
    model = initialize_new_embeddings(
        model, base_tokenizer, guided_tokenizer, new_tokens, method=init_method
    )
    return GTBuildResult(
        tokenizer=guided_tokenizer, model=model, motifs=motifs, num_tokens_added=len(new_tokens)
    )


def build_baseline_tokenizer_and_model(
    base_model_name: str,
    extra_tokens: list[str],
    num_labels: int,
    init_method: str = "mean_subword",
    trust_remote_code: bool = True,
):
    """Shared path for the random_tokens / freq_tokens ablations: plain HF
    tokenizer + add_tokens, no GT motif-aware tokenization (these baselines
    only test vocabulary content, not the longest-match tokenization
    mechanism, matching the paper's ablation design)."""
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=trust_remote_code)
    base_tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=trust_remote_code)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_name, num_labels=num_labels, trust_remote_code=trust_remote_code
    )
    added = add_tokens_to_tokenizer(tokenizer, [t.lower() for t in extra_tokens])
    model = initialize_new_embeddings(
        model, base_tokenizer, tokenizer, [t.lower() for t in extra_tokens], method=init_method
    )
    return tokenizer, model, added
