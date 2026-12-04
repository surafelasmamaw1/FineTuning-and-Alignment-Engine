# LLM Fine-Tuning & Alignment Engine

Hi, I'm **Surafel Asmamaw** — this is my personal engineering and experimentation repository for post-training, aligning, and evaluating Large Language Models (LLMs).

I maintain this workspace to study and build reproducible LLM post-training pipelines—moving from supervised instruction tuning (SFT) to preference alignment (DPO, IPO, KTO, ORPO) and online reinforcement learning (GRPO, EBFT)—without rewriting boilerplate for every experiment.

> My notes on alignment trade-offs and reproducibility live in [docs/research_roadmap.md](docs/research_roadmap.md), and utility/CLI helpers are documented in [docs/cli_and_utilities_guide.md](docs/cli_and_utilities_guide.md).

## Why I Maintain This Repo

- **One declarative config per run:** Every experiment is driven by a validated YAML file (`src/axolotl/utils/schemas/config.py`) so hyperparameters, prompt templates, and hardware settings stay auditable.
- **Hands-on systems & ML engineering:** Beyond running training jobs, I use this codebase to practice defensive Python engineering—hardening runtime validation, improving type safety, and writing fast unit tests for core utilities.
- **End-to-end workflow:** Covers dataset tokenization/packing, LoRA/QLoRA & full fine-tuning, distributed scaling (DeepSpeed, FSDP2), vLLM-backed RL rollouts, and GGUF export.

## Training & Alignment Methods I Work With

| Method | Config Key | Use Case |
| :--- | :--- | :--- |
| **SFT** | *(default)* | Supervised instruction and chat fine-tuning |
| **DPO / IPO** | `rl: dpo` | Paired preference optimization (`chosen` vs `rejected`) |
| **KTO** | `rl: kto` | Alignment from unpaired binary feedback |
| **ORPO** | `rl: orpo` | Single-stage alignment without a separate reference model |
| **GRPO** | `rl: grpo` | Online RL with verifiable reward functions |
| **EBFT** | `rl: ebft` | Feature-matching rewards from internal representations |

## What I've Improved So Far

- **New Utilities & Diagnostics:** Added `summarize_model_parameters` (`src/axolotl/utils/model_stats.py`) for trainable parameter ratio reporting, `format_run_summary` (`src/axolotl/utils/run_summary.py`) for config summaries, `count_fp32_norm_modules` (`src/axolotl/utils/fp32_norms.py`), and `is_forkserver_supported` (`src/axolotl/utils/forkserver.py`).
- **Safer Input & Runtime Validation:** Added `validate()` bounds checks on `PreprocessCliArgs` and `VllmServeCliArgs`, `[0.0, 1.0]` probability checks in `LabelDropout`, positive-integer validation for dataset worker env vars (`get_default_process_count`), whitespace/segment guards in dynamic module loading (`get_cls_from_module_str`), bounds checking in `reward_worker_main`, and missing-directory guards in `determine_last_checkpoint`.
- **Type Safety & Tracking Hygiene:** Added explicit type annotations across dictionary, environment, logging, GPU memory benchmarking, LoRA/FP32 precision, weight conversion, experiment tracking (`wandb`, `trackio`, `mlflow`, `comet`), CLI, and stream-tee utilities, plus set-based CUDA 13 path deduplication.
- **Unit Testing:** Added standalone unit tests across `tests/utils/test_utility_hardening.py`, `tests/utils/test_model_stats.py`, and `tests/utils/test_run_summary.py` that run without requiring a GPU.

```bash
PYTHONPATH=src python -m unittest tests/utils/test_utility_hardening.py tests/utils/test_model_stats.py tests/utils/test_run_summary.py -v
```

## Quickstart

```bash
# 1. Tokenize and inspect label masking before training
axolotl preprocess config.yaml --debug

# 2. Launch training (single or multi-GPU)
axolotl train config.yaml

# 3. Test interactively or merge LoRA weights
axolotl inference config.yaml
axolotl merge-lora config.yaml
```

## Codebase Layout

```text
src/axolotl/
  cli/                 # CLI commands (train, preprocess, inference, merge_lora, export, vllm_serve)
  core/                # Trainer builders and custom SFT / DPO / GRPO / Async GRPO trainers
  loaders/             # Model, tokenizer, processor, and adapter loaders
  prompt_strategies/   # Dataset formatting and tokenization strategies
  utils/               # Config schemas, distributed helpers, quantization, logging, benchmarking
  integrations/        # Optional kernel and experiment-tracking integrations
examples/              # Reference YAML configs across model families
tests/                 # Unit and integration test suites
```

## License & Credit

Licensed under the [Apache License 2.0](LICENSE). Built on top of the open-source [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) framework.
