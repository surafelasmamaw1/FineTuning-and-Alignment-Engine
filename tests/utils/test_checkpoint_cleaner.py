"""Unit tests for axolotl.utils.checkpoint_cleaner."""

import tempfile
import unittest
from pathlib import Path

from axolotl.utils.checkpoint_cleaner import (
    list_numbered_checkpoints,
    select_checkpoints_to_prune,
)


class TestCheckpointCleaner(unittest.TestCase):
    """Tests for checkpoint listing and retention selection."""

    def test_select_checkpoints_to_prune(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("checkpoint-100", "checkpoint-20", "checkpoint-300", "other"):
                (root / name).mkdir()
            listed = [p.name for p in list_numbered_checkpoints(root)]
            self.assertEqual(listed, ["checkpoint-20", "checkpoint-100", "checkpoint-300"])
            prune = [p.name for p in select_checkpoints_to_prune(root, keep_last=2)]
            self.assertEqual(prune, ["checkpoint-20"])

    def test_negative_keep_last_raises(self):
        with self.assertRaises(ValueError):
            select_checkpoints_to_prune(".", keep_last=-1)


if __name__ == "__main__":
    unittest.main()
