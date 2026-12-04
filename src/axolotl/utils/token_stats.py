"""Tokenization efficiency and byte-fallback analysis utilities."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TokenizationReport:
    """Summary metrics for tokenizer efficiency on a text corpus."""

    num_samples: int
    total_chars: int
    total_words: int
    total_tokens: int
    byte_fallback_tokens: int

    @property
    def chars_per_token(self) -> float:
        return self.total_chars / self.total_tokens if self.total_tokens else 0.0

    @property
    def tokens_per_word(self) -> float:
        return self.total_tokens / self.total_words if self.total_words else 0.0

    @property
    def byte_fallback_ratio(self) -> float:
        return (
            self.byte_fallback_tokens / self.total_tokens if self.total_tokens else 0.0
        )


def analyze_tokenization_efficiency(
    texts: Iterable[str], tokenizer: Any
) -> TokenizationReport:
    """Measure chars/token, tokens/word, and byte-fallback token ratio."""
    num_samples = 0
    total_chars = 0
    total_words = 0
    total_tokens = 0
    byte_fallback_tokens = 0

    for text in texts:
        if not text:
            continue
        num_samples += 1
        total_chars += len(text)
        total_words += len(text.split())
        ids = tokenizer.encode(text, add_special_tokens=False)
        total_tokens += len(ids)
        if hasattr(tokenizer, "convert_ids_to_tokens"):
            tokens = tokenizer.convert_ids_to_tokens(ids)
            byte_fallback_tokens += sum(
                1 for tok in tokens if tok.startswith("<0x") or "\ufffd" in tok
            )

    return TokenizationReport(
        num_samples=num_samples,
        total_chars=total_chars,
        total_words=total_words,
        total_tokens=total_tokens,
        byte_fallback_tokens=byte_fallback_tokens,
    )
