"""Training step, effective batch size, and warmup schedule calculator."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingScheduleStats:
    """Computed optimizer step and warmup counts for a training run."""

    effective_batch_size: int
    steps_per_epoch: int
    total_steps: int
    warmup_steps: int


def compute_training_steps(
    num_samples: int,
    micro_batch_size: int = 1,
    gradient_accumulation_steps: int = 1,
    world_size: int = 1,
    num_epochs: float = 1.0,
    warmup_ratio: float = 0.0,
) -> TrainingScheduleStats:
    """Compute effective batch size, optimizer steps, and warmup steps."""
    if num_samples < 0:
        raise ValueError(f"num_samples must be non-negative, got {num_samples}.")
    if micro_batch_size <= 0 or gradient_accumulation_steps <= 0 or world_size <= 0:
        raise ValueError(
            "micro_batch_size, gradient_accumulation_steps, and world_size must be positive."
        )
    if num_epochs <= 0:
        raise ValueError(f"num_epochs must be positive, got {num_epochs}.")
    if not 0.0 <= warmup_ratio <= 1.0:
        raise ValueError(f"warmup_ratio must be in [0.0, 1.0], got {warmup_ratio}.")

    eff_batch = micro_batch_size * gradient_accumulation_steps * world_size
    steps_per_epoch = math.ceil(num_samples / eff_batch) if num_samples else 0
    total_steps = math.ceil(steps_per_epoch * num_epochs)
    warmup_steps = int(total_steps * warmup_ratio)
    return TrainingScheduleStats(
        effective_batch_size=eff_batch,
        steps_per_epoch=steps_per_epoch,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
    )
