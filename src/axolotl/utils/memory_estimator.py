"""VRAM and parameter memory estimation helpers for LLM fine-tuning."""

from __future__ import annotations

from dataclasses import dataclass

BYTES_PER_PARAM: dict[str, float] = {
    "fp32": 4.0,
    "float32": 4.0,
    "bf16": 2.0,
    "bfloat16": 2.0,
    "fp16": 2.0,
    "float16": 2.0,
    "int8": 1.0,
    "nf4": 0.5,
    "4bit": 0.5,
}


@dataclass(frozen=True)
class MemoryEstimate:
    """Estimated GPU memory breakdown in gigabytes."""

    weights_gb: float
    trainable_states_gb: float
    overhead_gb: float

    @property
    def total_gb(self) -> float:
        return self.weights_gb + self.trainable_states_gb + self.overhead_gb

    def format_summary(self) -> str:
        return (
            f"weights={self.weights_gb:.2f}GB | "
            f"states={self.trainable_states_gb:.2f}GB | "
            f"overhead={self.overhead_gb:.2f}GB | "
            f"total={self.total_gb:.2f}GB"
        )


def estimate_model_memory_gb(
    num_params: int,
    precision: str = "bf16",
    trainable_params: int | None = None,
    optimizer_bytes_per_param: float = 8.0,
    overhead_gb: float = 0.75,
) -> MemoryEstimate:
    """Estimate static model + optimizer/gradient memory in GB (excluding activations)."""
    if num_params < 0:
        raise ValueError(f"num_params must be non-negative, got {num_params}.")
    key = precision.lower().strip()
    if key not in BYTES_PER_PARAM:
        raise ValueError(
            f"Unsupported precision {precision!r}. Choose from {sorted(BYTES_PER_PARAM)}."
        )
    trainable = num_params if trainable_params is None else trainable_params
    if trainable < 0:
        raise ValueError(f"trainable_params must be non-negative, got {trainable}.")

    gb = 1024**3
    weights_gb = (num_params * BYTES_PER_PARAM[key]) / gb
    # 2 bytes/param grad (bf16/fp16) or 4 bytes (fp32) + optimizer states
    trainable_states_gb = (trainable * (4.0 + optimizer_bytes_per_param)) / gb
    return MemoryEstimate(
        weights_gb=weights_gb,
        trainable_states_gb=trainable_states_gb,
        overhead_gb=overhead_gb,
    )
