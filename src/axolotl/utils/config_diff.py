"""Config diffing utilities for comparing two experiment YAML mappings."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _flatten_mapping(
    data: Mapping[str, Any], prefix: str = ""
) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, val in data.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(val, Mapping):
            flat.update(_flatten_mapping(val, full_key))
        else:
            flat[full_key] = val
    return flat


def diff_configs(
    base: Mapping[str, Any], updated: Mapping[str, Any]
) -> dict[str, tuple[Any, Any]]:
    """Return ``{dotted_key: (old_val, new_val)}`` for keys that differ."""
    left = _flatten_mapping(base)
    right = _flatten_mapping(updated)
    diffs: dict[str, tuple[Any, Any]] = {}
    for key in sorted(set(left) | set(right)):
        old_val = left.get(key, "<missing>")
        new_val = right.get(key, "<missing>")
        if old_val != new_val:
            diffs[key] = (old_val, new_val)
    return diffs


def format_config_diff(
    base: Mapping[str, Any], updated: Mapping[str, Any]
) -> str:
    """Format differences between two configs as a readable table."""
    diffs = diff_configs(base, updated)
    if not diffs:
        return "No configuration differences."
    return "\n".join(
        f"{key}: {old_val!r} -> {new_val!r}"
        for key, (old_val, new_val) in diffs.items()
    )
