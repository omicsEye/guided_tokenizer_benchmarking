"""Batch tokenization helper for the classification head — all models here
use AutoModelForSequenceClassification, so this just standardizes the
tokenize+collate step across the four tokenizer families."""
from __future__ import annotations

from datasets import DatasetDict
from transformers import PreTrainedTokenizerBase


def tokenize_dataset(ds: DatasetDict, tokenizer: PreTrainedTokenizerBase, max_length: int) -> DatasetDict:
    def _tokenize(batch):
        return tokenizer(
            batch["sequence"], truncation=True, max_length=max_length, padding="max_length"
        )

    tokenized = ds.map(_tokenize, batched=True, desc="tokenizing")
    keep = {"input_ids", "attention_mask", "token_type_ids", "label"}
    for split in tokenized:
        drop = [c for c in tokenized[split].column_names if c not in keep]
        tokenized[split] = tokenized[split].remove_columns(drop)
    tokenized.set_format("torch")
    return tokenized
