"""Unit tests for hardened utility helpers."""

import os
import unittest
from unittest.mock import patch

from axolotl.cli.args import PreprocessCliArgs, TrainerCliArgs, VllmServeCliArgs
from axolotl.utils.cuda13 import prepend_cu13_ld_library_path
from axolotl.utils.datasets import get_default_process_count
from axolotl.utils.forkserver import forkserver_preload_modules, is_forkserver_supported
from axolotl.utils.import_helper import get_cls_from_module_str, is_module_available
from axolotl.utils.reward_worker import reward_worker_main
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


class TestCuda13LibraryPath(unittest.TestCase):
    """Tests for prepend_cu13_ld_library_path deduplication."""

    def test_prepends_and_deduplicates_paths(self):
        with patch("axolotl.utils.cuda13.cu13_library_path", return_value="/cu13/lib"):
            result = prepend_cu13_ld_library_path("/usr/lib:/cu13/lib:/usr/lib:")
        self.assertEqual(result, "/cu13/lib:/usr/lib")


class _FakeConn:
    def __init__(self, messages):
        self._messages = iter(messages)
        self.sent = []

    def recv(self):
        try:
            return next(self._messages)
        except StopIteration as exc:
            raise EOFError from exc

    def send(self, payload):
        self.sent.append(payload)


class TestRewardWorkerMain(unittest.TestCase):
    """Tests for reward_worker_main dispatch and bounds checking."""

    def test_valid_and_out_of_range_calls(self):
        conn = _FakeConn([(0, {"x": 2}), (3, {"x": 1}), (-1, {"x": 1})])
        reward_worker_main(conn, [lambda x: [x * 10]])
        self.assertEqual(conn.sent[0], (True, [20]))
        self.assertFalse(conn.sent[1][0])
        self.assertIn("IndexError", conn.sent[1][1])
        self.assertFalse(conn.sent[2][0])
        self.assertIn("IndexError", conn.sent[2][1])


class TestCliArgsValidation(unittest.TestCase):
    """Tests for PreprocessCliArgs and VllmServeCliArgs bounds validation."""

    def test_preprocess_cli_args_validate(self):
        PreprocessCliArgs(debug_num_examples=0).validate()
        with self.assertRaises(ValueError):
            PreprocessCliArgs(debug_num_examples=-1).validate()

    def test_trainer_cli_args_validate(self):
        TrainerCliArgs(debug_num_examples=2).validate()
        with self.assertRaises(ValueError):
            TrainerCliArgs(debug_num_examples=-3).validate()

    def test_is_module_available(self):
        self.assertTrue(is_module_available("pathlib"))
        self.assertFalse(is_module_available("nonexistent_pkg_xyz_123"))
        self.assertFalse(is_module_available("   "))

    def test_vllm_serve_cli_args_validate(self):
        VllmServeCliArgs(gpu_memory_utilization=0.85, port=8000).validate()
        for bad in (
            VllmServeCliArgs(gpu_memory_utilization=0.0),
            VllmServeCliArgs(gpu_memory_utilization=1.2),
            VllmServeCliArgs(port=0),
            VllmServeCliArgs(tensor_parallel_size=-1),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    bad.validate()


class TestForkserverHelpers(unittest.TestCase):
    """Tests for forkserver support detection and preload list."""

    def test_forkserver_helpers(self):
        self.assertIsInstance(is_forkserver_supported(), bool)
        modules = forkserver_preload_modules()
        self.assertIn("__main__", modules)


if __name__ == "__main__":
    unittest.main()
