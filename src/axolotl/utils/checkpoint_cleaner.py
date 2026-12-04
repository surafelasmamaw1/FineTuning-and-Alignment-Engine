"""Checkpoint discovery and retention planning helpers."""

from __future__ import annotations

from pathlib import Path


def list_numbered_checkpoints(output_dir: str | Path) -> list[Path]:
    """Return ``checkpoint-<step>`` directories sorted ascending by step number."""
    root = Path(output_dir)
    if not root.exists():
        return []
    candidates = [
        p
        for p in root.iterdir()
        if p.is_dir() and p.name.startswith("checkpoint-") and p.name.split("-")[-1].isdigit()
    ]
    return sorted(candidates, key=lambda p: int(p.name.split("-")[-1]))


def select_checkpoints_to_prune(
    output_dir: str | Path, keep_last: int = 2
) -> list[Path]:
    """Return older checkpoint paths that exceed ``keep_last`` most recent ones."""
    if keep_last < 0:
        raise ValueError(f"keep_last must be non-negative, got {keep_last}.")
    checkpoints = list_numbered_checkpoints(output_dir)
    if keep_last == 0:
        return checkpoints
    if len(checkpoints) <= keep_last:
        return []
    return checkpoints[:-keep_last]
