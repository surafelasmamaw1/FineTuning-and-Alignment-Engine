"""Unit tests for axolotl.utils.run_summary."""

import unittest

from axolotl.utils.run_summary import (
    detect_training_method,
    format_run_summary,
    summarize_run_to_dict,
)


class TestRunSummary(unittest.TestCase):
    """Tests for training method detection and run summary formatting."""

    def test_detect_training_method(self):
        self.assertEqual(detect_training_method({}), "SFT")
        self.assertEqual(detect_training_method({"rl": "dpo"}), "DPO")
        self.assertEqual(detect_training_method({"rl": "grpo"}), "GRPO")
        self.assertEqual(
            detect_training_method({"pretraining_dataset": [{"path": "ds"}]}),
            "PRETRAINING",
        )

    def test_format_run_summary_contains_key_fields(self):
        cfg = {
            "base_model": "meta-llama/Llama-3.1-8B-Instruct",
            "adapter": "qlora",
            "rl": "dpo",
            "sequence_len": 4096,
            "learning_rate": 5e-5,
            "micro_batch_size": 2,
            "gradient_accumulation_steps": 4,
            "output_dir": "./outputs/dpo-run",
        }
        summary = format_run_summary(cfg)
        self.assertIn("DPO", summary)
        self.assertIn("meta-llama/Llama-3.1-8B-Instruct", summary)
        self.assertIn("qlora", summary)
        self.assertIn("4096", summary)
        self.assertIn("./outputs/dpo-run", summary)
        self.assertIn("8", summary)

        as_dict = summarize_run_to_dict(cfg)
        self.assertEqual(as_dict["effective_batch_size"], 8)


if __name__ == "__main__":
    unittest.main()
