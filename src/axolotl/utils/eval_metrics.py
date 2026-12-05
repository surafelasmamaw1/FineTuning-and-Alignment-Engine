"""Lightweight, dependency-free NLP evaluation metrics for held-out test sets."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class EvalMetricsSummary:
    """Aggregated evaluation metrics across a batch of predictions."""

    num_examples: int
    exact_match: float
    token_f1: float


def _normalize_tokens(text: str) -> list[str]:
    return " ".join(text.strip().lower().split()).split()


def compute_exact_match(prediction: str, reference: str) -> float:
    """Return 1.0 if normalized prediction matches reference, else 0.0."""
    return (
        1.0
        if " ".join(prediction.strip().split()) == " ".join(reference.strip().split())
        else 0.0
    )


def compute_token_f1(prediction: str, reference: str) -> float:
    """Compute whitespace-token F1 overlap between prediction and reference."""
    pred_tokens = _normalize_tokens(prediction)
    ref_tokens = _normalize_tokens(reference)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def evaluate_prediction_batch(
    predictions: Sequence[str], references: Sequence[str]
) -> EvalMetricsSummary:
    """Compute average Exact Match and Token F1 over aligned sequences."""
    if len(predictions) != len(references):
        raise ValueError(
            f"Length mismatch: {len(predictions)} predictions vs {len(references)} references."
        )
    if not predictions:
        return EvalMetricsSummary(num_examples=0, exact_match=0.0, token_f1=0.0)

    ems = [compute_exact_match(p, r) for p, r in zip(predictions, references)]
    f1s = [compute_token_f1(p, r) for p, r in zip(predictions, references)]
    n = len(predictions)
    return EvalMetricsSummary(
        num_examples=n,
        exact_match=sum(ems) / n,
        token_f1=sum(f1s) / n,
    )
