"""Unit tests for axolotl.utils.dataset_split."""

import unittest

from axolotl.utils.dataset_split import (
    compute_text_fingerprint,
    split_and_verify_no_overlap,
    verify_disjoint_splits,
)


class TestDatasetSplit(unittest.TestCase):
    """Tests for deterministic zero-overlap dataset splitting."""

    def test_split_deduplicates_and_prevents_leakage(self):
        rows = [{"instruction": f"prompt {i}"} for i in range(20)]
        rows.append({"instruction": "  prompt   0  "})  # duplicate with extra whitespace
        train, val, test = split_and_verify_no_overlap(
            rows, val_ratio=0.1, test_ratio=0.1, seed=42
        )
        self.assertEqual(len(train) + len(val) + len(test), 20)
        train_fps = {compute_text_fingerprint(r["instruction"]) for r in train}
        val_fps = {compute_text_fingerprint(r["instruction"]) for r in val}
        test_fps = {compute_text_fingerprint(r["instruction"]) for r in test}
        self.assertTrue(train_fps.isdisjoint(val_fps))
        self.assertTrue(train_fps.isdisjoint(test_fps))
        self.assertTrue(val_fps.isdisjoint(test_fps))

    def test_invalid_ratios_raise(self):
        with self.assertRaises(ValueError):
            split_and_verify_no_overlap([], val_ratio=0.6, test_ratio=0.5)

    def test_verify_disjoint_splits(self):
        self.assertTrue(
            verify_disjoint_splits(
                [{"instruction": "a"}],
                [{"instruction": "b"}],
                [{"instruction": "c"}],
            )
        )
        self.assertFalse(
            verify_disjoint_splits(
                [{"instruction": "a"}],
                [{"instruction": "b"}],
                [{"instruction": "  a  "}],
            )
        )


if __name__ == "__main__":
    unittest.main()
