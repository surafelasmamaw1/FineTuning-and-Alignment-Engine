# CLI & Utility Helpers Guide

This guide documents the standalone utilities and validation helpers added in this workspace.

## Model Parameter Summary (`axolotl.utils.model_stats`)

Summarize total, frozen, and trainable parameter counts for any PyTorch model:

```python
from axolotl.utils.model_stats import summarize_model_parameters

stats = summarize_model_parameters(model)
print(stats.format_summary())
```

## Training Run Summary (`axolotl.utils.run_summary`)

Format a clean, human-readable overview of a YAML config before launching a run:

```python
from axolotl.utils.run_summary import format_run_summary

print(format_run_summary(cfg))
```

## Validation & Guardrails

- **CLI Arguments (`axolotl.cli.args`):** `PreprocessCliArgs.validate()` and `VllmServeCliArgs.validate()` enforce valid bounds on `debug_num_examples`, `gpu_memory_utilization`, `port`, `tensor_parallel_size`, `data_parallel_size`, and `max_model_len`.
- **Label Dropout (`axolotl.utils.label_dropout`):** `LabelDropout` verifies all `label_keep_prob` values are within `[0.0, 1.0]`.
- **FP32 Norms (`axolotl.utils.fp32_norms`):** `count_fp32_norm_modules(model)` inspects matching norm layers without mutating module state.
