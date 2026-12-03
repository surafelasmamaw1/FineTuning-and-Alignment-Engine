"""Unit tests for hardened utility helpers."""

import os
import unittest
from unittest.mock import patch

from axolotl.utils.datasets import get_default_process_count
from axolotl.utils.import_helper import get_cls_from_module_str
from axolotl.utils.tee import file_only_stream


class TestImportHelperHardening(unittest.TestCase):
    """Tests for get_cls_from_module_str edge cases."""

    def test_strips_surrounding_whitespace(self):
        cls = get_cls_from_module_str("  pathlib.Path  ")
        self.assertEqual(cls.__name__, "Path")

    def test_rejects_empty_segments(self):
        for bad_path in (".Path", "pathlib..Path", "pathlib."):
            with self.subTest(bad_path=bad_path):
                with self.assertRaises(ValueError):
                    get_cls_from_module_str(bad_path)


class TestDatasetProcessCountValidation(unittest.TestCase):
    """Tests for get_default_process_count environment variable validation."""

    def test_valid_num_proc(self):
        with patch.dict(os.environ, {"AXOLOTL_DATASET_NUM_PROC": "4"}, clear=True):
            self.assertEqual(get_default_process_count(), 4)

    def test_rejects_non_integer_and_non_positive(self):
        for bad_value in ("abc", "0", "-2"):
            with self.subTest(bad_value=bad_value):
                with patch.dict(
                    os.environ, {"AXOLOTL_DATASET_NUM_PROC": bad_value}, clear=True
                ):
                    with self.assertRaises(ValueError):
                        get_default_process_count()


class TestTeeFileOnlyWriter(unittest.TestCase):
    """Tests for _FileOnlyWriter behavior before a log file is prepared."""

    def test_write_returns_length_without_file(self):
        self.assertEqual(file_only_stream.write("hello"), 5)
        file_only_stream.flush()


if __name__ == "__main__":
    unittest.main()
