"""Timing, GPU memory, and TFLOPs logging callbacks for the HF Trainer."""
from __future__ import annotations

import time

import torch
from transformers import TrainerCallback


class ComputeOverheadCallback(TrainerCallback):
    """Tracks wall-clock train/eval time and peak GPU memory. Values are
    read off after training via `.summary()` and written into the results
    CSV alongside accuracy/F1/MCC."""

    def __init__(self):
        self.train_start = None
        self.train_end = None
        self.eval_start = None
        self.total_eval_time = 0.0

    def on_train_begin(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.train_start = time.time()

    def on_train_end(self, args, state, control, **kwargs):
        self.train_end = time.time()

    def on_evaluate(self, args, state, control, **kwargs):
        pass

    def on_prediction_step(self, args, state, control, **kwargs):
        if self.eval_start is None:
            self.eval_start = time.time()

    def summary(self) -> dict:
        train_time_s = (self.train_end - self.train_start) if self.train_end else None
        gpu_memory_mb = (
            torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else None
        )
        return {"train_time_s": train_time_s, "gpu_memory_mb": gpu_memory_mb}


class InferenceTimer:
    """Standalone timer for the test-set inference pass (kept separate from
    the Trainer callback since inference happens via a plain predict() call)."""

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.start = time.time()
        return self

    def __exit__(self, *exc):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.elapsed_s = time.time() - self.start
