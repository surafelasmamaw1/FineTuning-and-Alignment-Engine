"""Unit tests for axolotl.utils.run_summary."""

import unittest

from axolotl.utils.run_summary import detect_training_method, format_run_summary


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
        summary = format_run_summary(
            {
                "base_model": "meta-llama/Llama-3.1-8B-Instruct",
                "adapter": "qlora",
                "rl": "dpo",
                "sequence_len": 4096,
                "learning_rate": 5e-5,
                "output_dir": "./outputs/dpo-run",
            }
        )
        self.assertIn("DPO", summary)
        self.assertIn("meta-llama/Llama-3.1-8B-Instruct", summary)
        self.assertIn("qlora", summary)
        self.assertIn("4096", summary)
        self.assertIn("./outputs/dpo-run", summary)


if __name__ == "__main__":
    unittest.main()
