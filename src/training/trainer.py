"""Training loop: a thin config-driven wrapper around HF `Trainer`, matching
the metrics/checkpointing conventions established in the legacy
`fine_tune.py` (accuracy/F1-macro/MCC, best-model-at-end, early stopping)
but as clean, reusable, from-scratch code.
"""
from __future__ import annotations

import inspect

import numpy as np
import torch
from datasets import DatasetDict
from transformers import (
    EarlyStoppingCallback,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.config_schema import ExperimentConfig
from src.training.callbacks import ComputeOverheadCallback, InferenceTimer
from src.training.evaluation import compute_metrics, preprocess_logits_for_metrics


def build_training_arguments(cfg: ExperimentConfig, output_dir: str) -> TrainingArguments:
    t = cfg.training
    # transformers >=4.46 renamed `evaluation_strategy` to `eval_strategy`;
    # envs on this instance span both sides of that rename (mgx_nt is on 5.x
    # for NTv3 support, the rest are pinned well below 4.46).
    eval_strategy_kwarg = (
        "eval_strategy" if "eval_strategy" in TrainingArguments.__init__.__annotations__ else "evaluation_strategy"
    )
    return TrainingArguments(
        output_dir=output_dir,
        seed=t.seed,
        num_train_epochs=t.num_epochs,
        per_device_train_batch_size=t.train_batch_size,
        per_device_eval_batch_size=t.eval_batch_size,
        learning_rate=t.learning_rate,
        weight_decay=t.weight_decay,
        warmup_ratio=t.warmup_ratio,
        gradient_accumulation_steps=t.gradient_accumulation_steps,
        fp16=t.fp16 and torch.cuda.is_available(),
        save_strategy=t.save_strategy,
        save_total_limit=3,
        load_best_model_at_end=t.load_best_model_at_end,
        metric_for_best_model=t.metric_for_best_model,
        greater_is_better=True,
        logging_strategy="epoch",
        report_to=["wandb"] if cfg.use_wandb else [],
        run_name=cfg.experiment_id,
        **{eval_strategy_kwarg: t.eval_strategy},
    )


def run_training(
    cfg: ExperimentConfig,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    tokenized_ds: DatasetDict,
) -> dict:
    """Train, evaluate on validation (for model selection) and test (for
    reporting), and return a flat dict of metrics + timing/memory stats."""
    set_seed(cfg.training.seed)
    output_dir = str(cfg.output_dir)

    overhead_cb = ComputeOverheadCallback()
    callbacks = [overhead_cb]
    if cfg.training.early_stopping_patience > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=cfg.training.early_stopping_patience))

    # transformers >=4.46 renamed the `tokenizer` kwarg to `processing_class`
    # (see build_training_arguments' eval_strategy rename for why envs differ).
    tokenizer_kwarg = (
        "processing_class" if "processing_class" in inspect.signature(Trainer.__init__).parameters else "tokenizer"
    )
    trainer = Trainer(
        model=model,
        args=build_training_arguments(cfg, output_dir),
        train_dataset=tokenized_ds["train"],
        eval_dataset=tokenized_ds["validation"],
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        callbacks=callbacks,
        **{tokenizer_kwarg: tokenizer},
    )
    trainer.train()

    with InferenceTimer() as timer:
        test_output = trainer.predict(tokenized_ds["test"])

    results = {f"test_{k.replace('test_', '')}": v for k, v in test_output.metrics.items()}
    results.update(overhead_cb.summary())
    results["inference_time_s"] = timer.elapsed_s
    results["num_test_examples"] = len(tokenized_ds["test"])
    return results, trainer
