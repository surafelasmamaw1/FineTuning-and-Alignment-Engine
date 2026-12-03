# LLM Post-Training Research Roadmap

This document outlines the experimental themes, reproducibility standards, and engineering priorities explored in this repository.

## 1. Alignment & Post-Training Paradigms

| Stage | Method | Research Focus |
| :--- | :--- | :--- |
| **Instruction Tuning** | SFT | Label masking, sample packing efficiency, and chat template consistency |
| **Offline Preference Alignment** | DPO / IPO / KTO / ORPO | Sensitivity to `beta`, reference-free alignment trade-offs, and unpaired feedback |
| **Online RL with Verifiable Rewards** | GRPO / Async GRPO | Reward-worker isolation, vLLM rollout throughput, and stability |
| **Representation Alignment** | EBFT | Feature-matching objectives using internal model representations |

## 2. Reproducibility & Systems Engineering Checklist

- **Deterministic Configuration:** Define every training run through a single validated YAML config (`src/axolotl/utils/schemas/config.py`).
- **Precision Hygiene:** Keep LoRA master weights/gradients in FP32 when needed (`src/axolotl/utils/lora_precision.py`) and isolate IEEE FP32 cuBLAS overrides (`src/axolotl/utils/fp32_precision.py`).
- **Environment & Input Validation:** Fail fast on invalid worker counts, broken module import strings, or out-of-range reward worker indices.
- **Automated Verification:** Run unit tests after utility changes:

```bash
PYTHONPATH=src python -m unittest tests/utils/test_utility_hardening.py -v
```
