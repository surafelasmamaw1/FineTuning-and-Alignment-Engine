"""helper functions for datasets"""

import os

from axolotl.utils.logging import get_logger

LOG = get_logger(__name__)


def _parse_positive_int_env(env_var: str) -> int | None:
    """Parse a positive integer from an environment variable if set."""
    raw = os.environ.get(env_var)
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Environment variable {env_var} must be a positive integer, got {raw!r}."
        ) from exc
    if value <= 0:
        raise ValueError(
            f"Environment variable {env_var} must be a positive integer, got {value}."
        )
    return value


def get_default_process_count() -> int | None:
    """Return the default dataset processing worker count from env or CPU count."""
    if (num_proc := _parse_positive_int_env("AXOLOTL_DATASET_NUM_PROC")) is not None:
        return num_proc
    if (
        num_proc := _parse_positive_int_env("AXOLOTL_DATASET_PROCESSES")
    ) is not None:
        LOG.warning(
            "AXOLOTL_DATASET_PROCESSES and `dataset_processes` are deprecated and will be "
            "removed in a future version. Please use `dataset_num_proc` instead."
        )
        return num_proc
    if (num_proc := _parse_positive_int_env("RUNPOD_CPU_COUNT")) is not None:
        return num_proc
    return os.cpu_count()
