"""Unit tests for axolotl.utils.experiment_tracker."""

import tempfile
import unittest
from pathlib import Path

from axolotl.utils.experiment_tracker import (
    best_experiment_by_metric,
    load_experiment_records,
    log_experiment_record,
)


class TestExperimentTracker(unittest.TestCase):
    """Tests for JSONL experiment logging and metric selection."""

    def test_log_load_and_best_metric(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "runs.jsonl"
            log_experiment_record(ledger, "run_a", {"eval_loss": 2.4, "f1": 0.4})
            log_experiment_record(ledger, "run_b", {"eval_loss": 1.8, "f1": 0.6})
            records = load_experiment_records(ledger)
            self.assertEqual(len(records), 2)
            best_loss = best_experiment_by_metric(records, "eval_loss", minimize=True)
            best_f1 = best_experiment_by_metric(records, "f1", minimize=False)
            self.assertIsNotNone(best_loss)
            self.assertEqual(best_loss["run_name"], "run_b")
            self.assertEqual(best_f1["run_name"], "run_b")

    def test_missing_ledger_returns_empty(self):
        self.assertEqual(load_experiment_records("nonexistent_ledger_xyz.jsonl"), [])
        self.assertIsNone(best_experiment_by_metric([], "eval_loss"))


if __name__ == "__main__":
    unittest.main()
