"""Vocabulary expansion + embedding initialization, independent of the
`guided_tokenizer.model_utils.augment_model` implementation (which has two
known issues we work around — see gt_wrapper.py docstring): OOV detection
via `== unk_token_id` rather than `is None`, and support for a
`random` init mode for the gt_random_init ablation.
"""
from __future__ import annotations

import torch
from transformers import AddedToken, PreTrainedModel, PreTrainedTokenizerBase


def new_tokens_not_in_vocab(tokenizer: PreTrainedTokenizerBase, tokens: list[str]) -> list[str]:
    unk_id = tokenizer.unk_token_id
    out = []
    for t in tokens:
        tid = tokenizer.convert_tokens_to_ids(t)
        if tid is None or tid == unk_id:
            out.append(t)
    return out


def add_tokens_to_tokenizer(tokenizer: PreTrainedTokenizerBase, tokens: list[str]) -> int:
    """Add tokens as atomic AddedToken entries. Returns number actually added."""
    to_add = new_tokens_not_in_vocab(tokenizer, tokens)
    if not to_add:
        return 0
    added_tokens = [AddedToken(t, single_word=True, lstrip=False, rstrip=False, normalized=False) for t in to_add]
    return tokenizer.add_tokens(added_tokens)


def _embedding_weight(model: PreTrainedModel) -> torch.nn.Parameter:
    return model.base_model.embeddings.word_embeddings.weight


def initialize_new_embeddings(
    model: PreTrainedModel,
    base_tokenizer: PreTrainedTokenizerBase,
    adapted_tokenizer: PreTrainedTokenizerBase,
    new_tokens: list[str],
    method: str = "mean_subword",
) -> PreTrainedModel:
    """Resize embeddings and initialize rows for `new_tokens`.

    method="mean_subword": mean of the base tokenizer's BPE decomposition
      of each new token's embedding (the GT default).
    method="random": Gaussian init scaled to the existing embedding std
      (the gt_random_init ablation — same token *selection*, different init).
    """
    model.resize_token_embeddings(len(adapted_tokenizer))
    weight = _embedding_weight(model)
    base_weight = _embedding_weight(model) if base_tokenizer is adapted_tokenizer else None

    with torch.no_grad():
        emb_std = weight[: len(base_tokenizer)].std().item()
        for token in new_tokens:
            token_id = adapted_tokenizer.convert_tokens_to_ids(token)
            if token_id is None:
                continue
            if method == "random":
                weight[token_id] = torch.randn(weight.shape[1]) * emb_std
                continue
            sub_ids = base_tokenizer.convert_tokens_to_ids(base_tokenizer.tokenize(token))
            sub_ids = [i for i in sub_ids if i is not None and i != base_tokenizer.unk_token_id]
            if not sub_ids:
                weight[token_id] = torch.randn(weight.shape[1]) * emb_std
            else:
                weight[token_id] = weight[sub_ids].mean(dim=0)
    return model
