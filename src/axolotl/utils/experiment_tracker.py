"""Lightweight JSONL experiment tracking ledger for reproducible runs."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def log_experiment_record(
    ledger_path: str | Path,
    run_name: str,
    metrics: Mapping[str, float | int],
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Append a timestamped experiment record to a JSONL ledger file."""
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "metrics": dict(metrics),
        "metadata": dict(metadata or {}),
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def load_experiment_records(ledger_path: str | Path) -> list[dict[str, Any]]:
    """Load all experiment records from a JSONL ledger file."""
    path = Path(ledger_path)
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def best_experiment_by_metric(
    records: list[dict[str, Any]], metric: str, *, minimize: bool = True
) -> dict[str, Any] | None:
    """Return the record with the best (lowest or highest) value for ``metric``."""
    candidates = [r for r in records if metric in r.get("metrics", {})]
    if not candidates:
        return None
    selector = min if minimize else max
    return selector(candidates, key=lambda r: r["metrics"][metric])
