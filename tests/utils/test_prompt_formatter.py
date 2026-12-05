"""Unit tests for axolotl.utils.prompt_formatter."""

import unittest

from axolotl.utils.prompt_formatter import (
    filter_by_char_budget,
    format_alpaca_prompt,
    format_chat_messages,
)


class TestPromptFormatter(unittest.TestCase):
    """Tests for Alpaca/ChatML formatting and char-budget filtering."""

    def test_format_alpaca_prompt(self):
        with_input = format_alpaca_prompt("Translate", "Hello")
        self.assertIn("### Input:\nHello", with_input)
        without_input = format_alpaca_prompt("Summarize")
        self.assertNotIn("### Input:", without_input)

    def test_format_chat_messages(self):
        chat = format_chat_messages(
            [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
        )
        self.assertIn("<|im_start|>user\nHi<|im_end|>", chat)
        self.assertIn("<|im_start|>assistant\nHello<|im_end|>", chat)

    def test_filter_by_char_budget(self):
        rows = [
            {"instruction": "short", "output": "ok"},
            {"instruction": "x" * 100, "output": "y" * 100},
        ]
        kept = filter_by_char_budget(rows, max_chars=20)
        self.assertEqual(len(kept), 1)
        with self.assertRaises(ValueError):
            filter_by_char_budget(rows, max_chars=0)


if __name__ == "__main__":
    unittest.main()
