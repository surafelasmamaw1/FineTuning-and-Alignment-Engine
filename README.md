# LLM Research & Scholarship Workbench

A config-driven research and engineering workspace for post-training, aligning, and evaluating Large Language Models (LLMs), built on the open-source [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) framework (Apache-2.0) with additional reliability, input-validation, type-safety, and unit-testing improvements.

> See [docs/research_roadmap.md](docs/research_roadmap.md) for the alignment research roadmap and reproducibility checklist.

## Overview

Modern LLM post-training spans multiple paradigms—from supervised instruction tuning to preference optimization and online reinforcement learning. This repository organizes those workflows behind declarative YAML configurations (`src/axolotl/utils/schemas/config.py`) so experiments remain reproducible, modular, and easy to audit.

### Supported Training & Alignment Methods

| Method | Config Key | Purpose |
| :--- | :--- | :--- |
| **SFT** | *(default)* | Supervised fine-tuning on instruction/chat pairs |
| **DPO / IPO** | `rl: dpo` | Direct & Identity Preference Optimization on paired preference data |
| **KTO** | `rl: kto` | Kahneman-Tversky Optimization for unpaired binary feedback |
| **ORPO** | `rl: orpo` | Single-stage alignment without a separate reference model |
| **GRPO** | `rl: grpo` | Group Relative Policy Optimization with verifiable rewards |
| **EBFT** | `rl: ebft` | Feature-matching reinforcement learning from internal representations |

### Core Capabilities

- **Parameter-Efficient & Full Fine-Tuning:** LoRA, QLoRA, and full-parameter training via PyTorch, Hugging Face Transformers, PEFT, and TRL.
- **Distributed Scaling:** Multi-GPU training with DeepSpeed (ZeRO-2/ZeRO-3), FSDP2, context parallelism, and expert parallelism.
- **Fast RL Generation & Export:** vLLM serving integration (`axolotl vllm-serve`) and GGUF export (`axolotl export`) for local deployment.
- **Extensible Dataset Pipeline:** Built-in prompt strategies (`chat_template`, `alpaca`, `dpo`, `kto`, `orpo`) and sample packing.

## Repository Structure

```text
src/axolotl/
  cli/                 # CLI entry points (train, preprocess, inference, merge_lora, export, vllm_serve)
  core/                # Trainer builders and custom SFT / DPO / GRPO / Async GRPO trainers
  loaders/             # Model, tokenizer, processor, and adapter loaders
  prompt_strategies/   # Dataset formatting and tokenization strategies
  utils/               # Config schemas, distributed helpers, quantization, logging, and benchmarking
  integrations/        # Optional kernel and experiment-tracking integrations
examples/              # Reference YAML configs across model families
tests/                 # Unit and integration test suites
```

## Quickstart

```bash
# Validate config and inspect tokenized samples
axolotl preprocess config.yaml --debug

# Run training (single or multi-GPU)
axolotl train config.yaml

# Interactive inference or LoRA merge
axolotl inference config.yaml
axolotl merge-lora config.yaml
```

## Recent Engineering Improvements

- **Input & Environment Validation:** Added positive-integer validation for dataset worker environment variables (`get_default_process_count`), whitespace/segment checks in dynamic module loading (`get_cls_from_module_str`), reward-index bounds checks (`reward_worker_main`), and safe `output_dir` guards in checkpoint resolution (`determine_last_checkpoint`).
- **Type Safety & Diagnostics:** Added explicit type annotations across dictionary, environment, logging, benchmarking, precision, tracking (`wandb`, `trackio`, `mlflow`), CLI, and stream-tee utilities, and cleaned up GPU memory log formatting and CUDA 13 path deduplication.
- **Automated Verification:** Added standalone unit tests in `tests/utils/test_utility_hardening.py` (7 test cases).

Run the utility hardening tests locally:

```bash
PYTHONPATH=src python -m unittest tests/utils/test_utility_hardening.py -v
```

## Attribution & License

This repository is licensed under the [Apache License 2.0](LICENSE) and builds upon the open-source Axolotl project.
