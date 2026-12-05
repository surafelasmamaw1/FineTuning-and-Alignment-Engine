"""Unicode normalization and Ge'ez/Amharic script auditing utilities."""

from __future__ import annotations

import unicodedata


def normalize_unicode_text(text: str, *, collapse_whitespace: bool = True) -> str:
    """Normalize text to NFKC and optionally collapse repeated whitespace."""
    normalized = unicodedata.normalize("NFKC", text)
    if collapse_whitespace:
        return " ".join(normalized.split())
    return normalized.strip()


def is_geez_char(ch: str) -> bool:
    """Return True if ``ch`` is in the Ethiopic / Ge'ez Unicode blocks."""
    if not ch:
        return False
    code = ord(ch)
    return (
        0x1200 <= code <= 0x137F
        or 0x1380 <= code <= 0x139F
        or 0x2D80 <= code <= 0x2DDF
        or 0xAB00 <= code <= 0xAB2F
    )


def has_geez_script(text: str) -> bool:
    """Return True if ``text`` contains at least one Ethiopic/Ge'ez character."""
    return any(is_geez_char(ch) for ch in text)


def geez_char_ratio(text: str) -> float:
    """Return the fraction of non-whitespace characters in Ge'ez script."""
    non_ws = [ch for ch in text if not ch.isspace()]
    if not non_ws:
        return 0.0
    geez_count = sum(1 for ch in non_ws if is_geez_char(ch))
    return geez_count / len(non_ws)
