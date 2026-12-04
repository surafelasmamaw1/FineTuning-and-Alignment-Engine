"""Utilities for summarizing model parameter counts and trainable ratios."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelParameterStats:
    """Summary of total and trainable model parameters."""

    total_params: int
    trainable_params: int

    @property
    def frozen_params(self) -> int:
        return self.total_params - self.trainable_params

    @property
    def trainable_percentage(self) -> float:
        if self.total_params == 0:
            return 0.0
        return (self.trainable_params / self.total_params) * 100.0

    def memory_mb(self, bytes_per_param: float = 2.0) -> float:
        """Return estimated weight memory in megabytes for ``bytes_per_param``."""
        if bytes_per_param <= 0:
            raise ValueError(f"bytes_per_param must be positive, got {bytes_per_param}.")
        return (self.total_params * bytes_per_param) / (1024**2)

    def to_dict(self) -> dict[str, int | float]:
        """Serialize parameter counts and trainable percentage as a dictionary."""
        return {
            "total_params": self.total_params,
            "trainable_params": self.trainable_params,
            "frozen_params": self.frozen_params,
            "trainable_percentage": round(self.trainable_percentage, 4),
        }

    def format_summary(self) -> str:
        return (
            f"trainable params: {self.trainable_params:,} || "
            f"all params: {self.total_params:,} || "
            f"trainable%: {self.trainable_percentage:.4f}%"
        )


def summarize_model_parameters(model: Any) -> ModelParameterStats:
    """Compute total and trainable parameter counts for a model."""
    total = 0
    trainable = 0
    for param in model.parameters():
        num_params = param.numel()
        total += num_params
        if param.requires_grad:
            trainable += num_params
    return ModelParameterStats(total_params=total, trainable_params=trainable)
