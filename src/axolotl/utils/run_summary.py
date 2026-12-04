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


def format_run_summary(cfg: Mapping[str, Any]) -> str:
    """Format a concise multi-line summary of key training configuration fields."""
    method = detect_training_method(cfg)
    base_model = cfg.get("base_model") or "<unspecified>"
    adapter = cfg.get("adapter") or "full"
    seq_len = cfg.get("sequence_len", "default")
    lr = cfg.get("learning_rate", "default")
    output_dir = cfg.get("output_dir") or "<unspecified>"

    lines = [
        f"Training Method : {method}",
        f"Base Model      : {base_model}",
        f"Adapter         : {adapter}",
        f"Sequence Length : {seq_len}",
        f"Learning Rate   : {lr}",
        f"Output Dir      : {output_dir}",
    ]
    return "\n".join(lines)
