"""Prompt formatting and character-budget filtering helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def format_alpaca_prompt(instruction: str, input_text: str = "") -> str:
    """Format an Alpaca-style instruction prompt with optional input context."""
    inst = instruction.strip()
    inp = input_text.strip()
    if inp:
        return (
            "### Instruction:\n"
            f"{inst}\n\n"
            "### Input:\n"
            f"{inp}\n\n"
            "### Response:\n"
        )
    return f"### Instruction:\n{inst}\n\n### Response:\n"


def format_chat_messages(messages: Sequence[Mapping[str, str]]) -> str:
    """Format a sequence of role/content turns into a readable ChatML block."""
    blocks = []
    for msg in messages:
        role = msg.get("role", "user").strip()
        content = msg.get("content", "").strip()
        blocks.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    return "\n".join(blocks)


def filter_by_char_budget(
    records: Sequence[Mapping[str, Any]],
    *,
    max_chars: int,
    fields: Sequence[str] = ("instruction", "output"),
) -> list[Mapping[str, Any]]:
    """Keep records whose combined character length across ``fields`` fits ``max_chars``."""
    if max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars}.")
    return [
        rec
        for rec in records
        if sum(len(str(rec.get(f, ""))) for f in fields) <= max_chars
    ]
