"""Human-readable training configuration summary helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def detect_training_method(cfg: Mapping[str, Any]) -> str:
    """Infer the training paradigm label from an Axolotl config mapping."""
    rl = cfg.get("rl")
    if rl:
        return str(rl).upper()
    if cfg.get("pretraining_dataset"):
        return "PRETRAINING"
    return "SFT"


def summarize_run_to_dict(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Return a structured summary dictionary of key training configuration fields."""
    micro_bs = int(cfg.get("micro_batch_size") or 1)
    grad_accum = int(cfg.get("gradient_accumulation_steps") or 1)
    return {
        "training_method": detect_training_method(cfg),
        "base_model": cfg.get("base_model") or "<unspecified>",
        "adapter": cfg.get("adapter") or "full",
        "sequence_len": cfg.get("sequence_len", "default"),
        "learning_rate": cfg.get("learning_rate", "default"),
        "effective_batch_size": micro_bs * grad_accum,
        "output_dir": cfg.get("output_dir") or "<unspecified>",
    }


def format_run_summary(cfg: Mapping[str, Any]) -> str:
    """Format a concise multi-line summary of key training configuration fields."""
    summary = summarize_run_to_dict(cfg)
    lines = [
        f"Training Method      : {summary['training_method']}",
        f"Base Model           : {summary['base_model']}",
        f"Adapter              : {summary['adapter']}",
        f"Sequence Length      : {summary['sequence_len']}",
        f"Learning Rate        : {summary['learning_rate']}",
        f"Effective Batch Size : {summary['effective_batch_size']}",
        f"Output Dir           : {summary['output_dir']}",
    ]
    return "\n".join(lines)
