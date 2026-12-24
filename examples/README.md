# Examples and scripts

[Home](../README.md) · [Deployment](../docs/INFERENCE.md) · [Training](../docs/TRAINING.md) · [Validation](../docs/VALIDATION.md)

## Quick demos and training

| File | Purpose | Guide |
|---|---|---|
| [starter.jsonl](starter.jsonl) | Four sample multimodal questions paired with [chart.png](chart.png). | [Training](../docs/TRAINING.md#prepare-your-input) |
| [chart.png](chart.png) | Bundled sample chart used by Quick Start and tests. | [Deployment](../docs/INFERENCE.md#run-a-prompt) |
| [recover.py](recover.py) | Two-layer CPU walkthrough of Stage 1 ordering and Stage 2 joint recovery. | [Method](../docs/METHODS.md#stage-2--share-supervision-and-protect-a-correct-response) |
| [recover_qwen4.py](recover_qwen4.py) | Small 40-layer Qwen4 CPU integration demo (no downloads). | [Method](../docs/METHODS.md#run-the-native-qwen4-example) |
| [train.sh](train.sh) | `torchrun` launcher for single-node and multi-node FSDP2 training. | [Training](../docs/TRAINING.md#distributed-training) |

## Verification and inference helpers

| File | Purpose | Guide |
|---|---|---|
| [check_export.py](check_export.py) | Offline audit of all 2,198 layouts or cross-check of a local export against `results/layouts.csv`. | [Validation](../docs/VALIDATION.md#verify-an-export) |
| [check_nested.py](check_nested.py) | Header-only check verifying shrink plans match direct exports byte-for-byte. | [Validation](../docs/VALIDATION.md#check-every-adjacent-pair-offline) |
| [compare_prefix.py](compare_prefix.py) | Numerical equivalence check between a physical export and a masked full router. | [Method](../docs/METHODS.md#what-a-physical-export-changes) |
| [compare_mapped.py](compare_mapped.py) | Compare standard and `--mmap-ngram` CPU loaders on a verified Qwen4/Qwen3.8 export. | [Deployment](../docs/INFERENCE.md#does-mapping-change-the-output) |
| [measure_cpu.py](measure_cpu.py) | Measure single-process CPU peak RSS for a verified export. | [Deployment](../docs/INFERENCE.md#what-we-measured) |
| [deepseek_config.py](deepseek_config.py) | Generate the native DeepSeek-V4.1-Flash parallel config for a verified export. | [Deployment](../docs/INFERENCE.md#native-gpu-runtime) |
| [deepseek_layout.py](deepseek_layout.py) | Recompute native DeepSeek per-rank tensor bytes using meta tensors. | [Deployment](../docs/INFERENCE.md#reproduce-the-weight-layout-calculation) |

## Result table generators

| File | Purpose | Output |
|---|---|---|
| [budget_table.py](budget_table.py) | Regenerate the 71-row benchmark and weight-savings table from `src/nmoe/results.json`. | [results/budgets.csv](../results/budgets.csv) |
| [memory_table.py](memory_table.py) | Regenerate the 376-row per-GPU weight placement table from `nmoe.memory`. | [results/device-memory.csv](../results/device-memory.csv) |
