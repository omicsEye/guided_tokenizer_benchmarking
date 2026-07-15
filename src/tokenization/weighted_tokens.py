"""Weighted-token selection via input x gradient attribution on a model's
predictions, thresholded with the Kneedle elbow heuristic.

Reimplements the algorithm recovered from the legacy get_motifs.ipynb
(see benchmarking design notes): per-token attribution = ||grad * embedding||_2
summed/averaged over occurrences in the corpus, normalized to [0,1], then
KneeLocator(curve="convex", direction="decreasing") on the sorted-descending
score curve picks the cutoff rank.
"""
from __future__ import annotations

from collections import defaultdict

import torch
from kneed import KneeLocator
from transformers import PreTrainedModel, PreTrainedTokenizerBase


def _embedding_module(model: PreTrainedModel):
    return model.base_model.embeddings.word_embeddings


def token_importance_scores(
    encoding: dict,
    model: PreTrainedModel,
    target_label: int | None = None,
) -> torch.Tensor:
    """Input x gradient saliency for one example. `encoding` must contain
    'input_ids' and 'attention_mask' (unbatched, on model's device).
    If `target_label` is None, uses the model's own predicted class
    (matches the zero-shot scoring path used for gt_weighted with an
    untrained model; pass the ground-truth label for a fine-tuned checkpoint)."""
    embed_layer = _embedding_module(model)
    captured = {}

    def _hook(module, grad_input, grad_output):
        captured["grad"] = grad_output[0].detach()

    handle = embed_layer.register_full_backward_hook(_hook)
    model.zero_grad()
    input_ids = encoding["input_ids"].unsqueeze(0)
    attention_mask = encoding["attention_mask"].unsqueeze(0)
    embeds = embed_layer(input_ids)
    embeds.retain_grad()
    outputs = model(inputs_embeds=embeds, attention_mask=attention_mask)
    logits = outputs.logits
    label = target_label if target_label is not None else int(logits.argmax(dim=-1).item())
    logits[0, label].backward()
    handle.remove()

    grad = embeds.grad[0] if embeds.grad is not None else captured["grad"][0]
    attribution = (grad * embeds[0].detach()).norm(dim=-1)  # (seq_len,)
    return attribution.cpu()


def score_corpus(
    sequences: list[str],
    labels: list[int] | None,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 512,
    device: str = "cuda",
    use_ground_truth_labels: bool = False,
) -> tuple[dict[str, float], dict[str, int]]:
    """Accumulate per-token attribution across a corpus.

    Returns (average_score, token_freq) keyed by token string.
    """
    model = model.to(device).eval()
    score_sum: dict[str, float] = defaultdict(float)
    freq: dict[str, int] = defaultdict(int)

    for i, seq in enumerate(sequences):
        enc = tokenizer(seq, truncation=True, max_length=max_length, return_tensors="pt")
        enc = {k: v[0].to(device) for k, v in enc.items()}
        target = labels[i] if (use_ground_truth_labels and labels is not None) else None
        scores = token_importance_scores(enc, model, target_label=target)
        tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"].tolist())
        for tok, s in zip(tokens, scores.tolist()):
            if tok in tokenizer.all_special_tokens:
                continue
            score_sum[tok] += s
            freq[tok] += 1

    avg_score = {tok: score_sum[tok] / freq[tok] for tok in score_sum}
    return avg_score, freq


def zero_shot_embedding_norm_scores(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, min_token_len: int = 5
) -> dict[str, float]:
    """Static-embedding-norm variant of weighted tokens: no gradients, no
    labels — L2 norm of each vocab token's zero-shot embedding row."""
    embed = _embedding_module(model).weight.detach()
    vocab = tokenizer.get_vocab()
    scores = {}
    for tok, idx in vocab.items():
        clean = tok.replace("##", "").replace("Ġ", "")
        if len(clean) < min_token_len or tok in tokenizer.all_special_tokens:
            continue
        scores[tok] = float(embed[idx].norm(p=2))
    return scores


def elbow_threshold(scores: dict[str, float], curve: str = "convex", direction: str = "decreasing") -> float:
    """Kneedle elbow point on the sorted-descending score curve."""
    values = sorted(scores.values(), reverse=True)
    if len(values) < 3:
        return min(values) if values else 0.0
    x = list(range(len(values)))
    knee = KneeLocator(x, values, curve=curve, direction=direction)
    if knee.knee is None:
        return values[-1]
    return values[knee.knee]


def select_weighted_tokens(
    scores: dict[str, float],
    min_token_len: int = 5,
    curve: str = "convex",
    direction: str = "decreasing",
    max_tokens: int | None = None,
) -> list[str]:
    """Normalize scores to [0,1], find the elbow, keep tokens at/above it."""
    filtered = {t: s for t, s in scores.items() if len(t.replace("##", "").replace("Ġ", "")) >= min_token_len}
    if not filtered:
        return []
    lo, hi = min(filtered.values()), max(filtered.values())
    norm = {t: (s - lo) / (hi - lo + 1e-8) for t, s in filtered.items()}
    threshold = elbow_threshold(norm, curve=curve, direction=direction)
    kept = [t for t, s in norm.items() if s >= threshold]
    kept.sort(key=lambda t: (norm[t], len(t)), reverse=True)
    return kept[:max_tokens] if max_tokens else kept
