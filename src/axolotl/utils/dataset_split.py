"""Deterministic, zero-overlap train/val/test dataset splitting utilities."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Mapping, Sequence
from typing import Any


def compute_text_fingerprint(text: str) -> str:
    """Return a normalized SHA-256 fingerprint for deduplication."""
    normalized = " ".join(text.strip().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def split_and_verify_no_overlap(
    records: Sequence[Mapping[str, Any]],
    *,
    key: str = "instruction",
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """Split records into train/val/test while guaranteeing zero fingerprint overlap."""
    if not (0.0 <= val_ratio < 1.0 and 0.0 <= test_ratio < 1.0):
        raise ValueError("val_ratio and test_ratio must be in [0.0, 1.0).")
    if val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio + test_ratio must be strictly less than 1.0.")

    # Deduplicate by fingerprint before shuffling so identical prompts never leak across splits
    seen: set[str] = set()
    unique_records: list[Mapping[str, Any]] = []
    for rec in records:
        fp = compute_text_fingerprint(str(rec.get(key, "")))
        if fp not in seen:
            seen.add(fp)
            unique_records.append(rec)

    rng = random.Random(seed)
    rng.shuffle(unique_records)

    n = len(unique_records)
    n_val = int(n * val_ratio)
    n_test = int(n * test_ratio)
    n_train = n - n_val - n_test

    train = unique_records[:n_train]
    val = unique_records[n_train : n_train + n_val]
    test = unique_records[n_train + n_val :]
    return train, val, test


def verify_disjoint_splits(
    train: Sequence[Mapping[str, Any]],
    val: Sequence[Mapping[str, Any]],
    test: Sequence[Mapping[str, Any]],
    *,
    key: str = "instruction",
) -> bool:
    """Return True iff train, val, and test have zero overlapping fingerprints."""
    fps_train = {compute_text_fingerprint(str(r.get(key, ""))) for r in train}
    fps_val = {compute_text_fingerprint(str(r.get(key, ""))) for r in val}
    fps_test = {compute_text_fingerprint(str(r.get(key, ""))) for r in test}
    return (
        fps_train.isdisjoint(fps_val)
        and fps_train.isdisjoint(fps_test)
        and fps_val.isdisjoint(fps_test)
    )
