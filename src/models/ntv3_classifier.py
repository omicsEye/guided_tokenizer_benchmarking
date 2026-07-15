"""Sequence-classification wrapper for InstaDeepAI's NTv3 pretrained models.

NTv3 checkpoints (e.g. InstaDeepAI/NTv3_100M_pre) only register an
`AutoModelForMaskedLM` remote-code class — there's no classification head,
unlike NTv2's ESM-based checkpoints which have native
`AutoModelForSequenceClassification` support. This wrapper follows the same
backbone-embedding + head pattern used in InstaDeepAI's own NTv3 fine-tuning
tutorial (mean-pool the last hidden state over non-pad positions, then a
LayerNorm + Linear head), adapted from per-nucleotide annotation to
whole-sequence classification.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForMaskedLM, PreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput


class NTv3ForSequenceClassification(PreTrainedModel):
    def __init__(self, config, model_name: str, num_labels: int):
        super().__init__(config)
        self.num_labels = num_labels
        self.backbone = AutoModelForMaskedLM.from_pretrained(model_name, trust_remote_code=True)
        embed_dim = config.embed_dim
        self.layer_norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, num_labels)

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        # NTv3Tokenizer doesn't emit attention_mask (no padding-aware
        # model_input_names) — recover it from the pad token id instead.
        if attention_mask is None:
            attention_mask = (input_ids != self.config.pad_token_id).long()

        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        hidden = outputs.hidden_states[-1]  # (batch, seq_len, embed_dim)

        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

        logits = self.classifier(self.layer_norm(pooled))

        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(logits, labels)

        return SequenceClassifierOutput(loss=loss, logits=logits)


def build_ntv3_classifier(model_name: str, num_labels: int) -> NTv3ForSequenceClassification:
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    return NTv3ForSequenceClassification(config, model_name, num_labels)
