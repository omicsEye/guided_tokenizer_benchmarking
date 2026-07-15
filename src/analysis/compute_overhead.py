"""TFLOPs estimation for a forward pass, used to log compute overhead
alongside wall-clock timing (src/training/callbacks.py handles the latter)."""
from __future__ import annotations

from transformers import PreTrainedModel


def estimate_flops_per_forward(model: PreTrainedModel, seq_length: int, batch_size: int = 1) -> float:
    """2 * params * tokens is the standard transformer FLOPs-per-forward-pass
    approximation (Kaplan et al.); multiply by 3 for train (fwd+bwd) if needed."""
    num_params = sum(p.numel() for p in model.parameters())
    tokens = seq_length * batch_size
    return 2.0 * num_params * tokens


def estimate_flops_per_train_step(model: PreTrainedModel, seq_length: int, batch_size: int = 1) -> float:
    return 3.0 * estimate_flops_per_forward(model, seq_length, batch_size) / 3.0 * 3.0  # fwd + 2x bwd ~ 3x fwd
