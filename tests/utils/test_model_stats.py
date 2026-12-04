"""Unit tests for axolotl.utils.model_stats."""

import unittest

from axolotl.utils.model_stats import ModelParameterStats, summarize_model_parameters


class _FakeParam:
    def __init__(self, count: int, requires_grad: bool) -> None:
        self._count = count
        self.requires_grad = requires_grad

    def numel(self) -> int:
        return self._count


class _FakeModel:
    def __init__(self, params: list[_FakeParam]) -> None:
        self._params = params

    def parameters(self):
        return iter(self._params)


class TestModelParameterStats(unittest.TestCase):
    """Tests for parameter counting and formatting."""

    def test_summarize_mixed_trainable_and_frozen(self):
        model = _FakeModel(
            [
                _FakeParam(1_000, requires_grad=False),
                _FakeParam(250, requires_grad=True),
                _FakeParam(250, requires_grad=True),
            ]
        )
        stats = summarize_model_parameters(model)
        self.assertEqual(stats.total_params, 1_500)
        self.assertEqual(stats.trainable_params, 500)
        self.assertEqual(stats.frozen_params, 1_000)
        self.assertAlmostEqual(stats.trainable_percentage, 33.333333, places=4)
        self.assertIn("500", stats.format_summary())
        self.assertIn("1,500", stats.format_summary())

    def test_empty_model_returns_zero_percentage(self):
        stats = ModelParameterStats(total_params=0, trainable_params=0)
        self.assertEqual(stats.trainable_percentage, 0.0)
        self.assertEqual(stats.frozen_params, 0)

    def test_memory_mb_and_to_dict(self):
        stats = ModelParameterStats(total_params=1_048_576, trainable_params=262_144)
        self.assertAlmostEqual(stats.memory_mb(bytes_per_param=2.0), 2.0)
        self.assertEqual(
            stats.to_dict(),
            {
                "total_params": 1_048_576,
                "trainable_params": 262_144,
                "frozen_params": 786_432,
                "trainable_percentage": 25.0,
            },
        )
        with self.assertRaises(ValueError):
            stats.memory_mb(bytes_per_param=0)


if __name__ == "__main__":
    unittest.main()
