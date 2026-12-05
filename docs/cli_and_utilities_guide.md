# CLI & Utility Helpers Guide

This guide documents the standalone utilities and validation helpers added in this workspace.

## Model Parameter & Memory Utilities

- **`axolotl.utils.model_stats`:** `summarize_model_parameters(model)` returns total, frozen, and trainable parameter counts, `memory_mb()`, and `to_dict()` serialization.
- **`axolotl.utils.memory_estimator`:** `estimate_model_memory_gb(num_params, precision, trainable_params)`, `fits_in_vram()`, and `recommend_precision_for_vram()` estimate static weight + optimizer/gradient VRAM usage in GB and recommend `bf16`/`int8`/`4bit` for target GPU memory.

## Experiment, Evaluation & Dataset Helpers

- **`axolotl.utils.run_summary`:** `format_run_summary(cfg)` and `summarize_run_to_dict(cfg)` summarize model, method, adapter, learning rate, and effective batch size.
- **`axolotl.utils.eval_metrics`:** `compute_exact_match()`, `compute_token_f1()`, and `evaluate_prediction_batch()` compute dependency-free evaluation metrics on held-out test sets.
- **`axolotl.utils.prompt_formatter`:** `format_alpaca_prompt()`, `format_chat_messages()`, and `filter_by_char_budget()` format and filter instruction/chat datasets.
- **`axolotl.utils.experiment_tracker`:** `log_experiment_record()`, `load_experiment_records()`, and `best_experiment_by_metric()` maintain a local JSONL experiment ledger.
- **`axolotl.utils.text_normalizer`:** `normalize_unicode_text()`, `has_geez_script()`, and `geez_char_ratio()` audit and normalize Unicode / Ge'ez (Amharic) corpora.
- **`axolotl.utils.token_stats`:** `analyze_tokenization_efficiency(texts, tokenizer)` reports characters/token, tokens/word, and byte-fallback ratios (useful for non-Latin scripts like Ge'ez/Amharic).
- **`axolotl.utils.dataset_split`:** `split_and_verify_no_overlap(records)` and `verify_disjoint_splits()` deduplicate prompts by SHA-256 fingerprint before splitting into train/val/test with zero overlap.
- **`axolotl.utils.lr_calculator`:** `compute_training_steps(...)` computes effective batch size, steps per epoch, total optimizer steps, and warmup steps.
- **`axolotl.utils.checkpoint_cleaner`:** `list_numbered_checkpoints(output_dir)` and `select_checkpoints_to_prune(output_dir, keep_last)` manage checkpoint retention.
- **`axolotl.utils.config_diff`:** `diff_configs(base, updated)` and `format_config_diff(base, updated)` compare nested YAML configs side by side.

## Validation & Guardrails

- **CLI Arguments (`axolotl.cli.args`):** `PreprocessCliArgs.validate()`, `TrainerCliArgs.validate()`, and `VllmServeCliArgs.validate()` enforce valid bounds on CLI options.
- **Label Dropout (`axolotl.utils.label_dropout`):** `LabelDropout` verifies all `label_keep_prob` values are within `[0.0, 1.0]`.
- **FP32 Norms (`axolotl.utils.fp32_norms`):** `count_fp32_norm_modules(model)` inspects matching norm layers without mutating module state.
- **Module & Dict Helpers:** `is_module_available()` in `axolotl.utils.import_helper` and `deep_merge_dicts()` in `axolotl.utils.dict`.
