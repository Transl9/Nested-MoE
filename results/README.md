# Weight savings and benchmark scores

[简体中文](README.zh-CN.md) · [All 71 results](budgets.csv) · [Deployment](../docs/INFERENCE.md)

With **128 of 256 experts per layer**, Qwen3.5-35B-A3B uses **45.9% less weight storage** (65.39 → 35.37 GiB) and retains **97.1% of the pretrained model’s score** (70.97 vs. 73.11).

Each row in [budgets.csv](budgets.csv) covers one model and one expert count per routed layer.

| Column | Meaning |
|---|---|
| `weight_gib` | Total size of all exported weight tensors, including any tables placed on the CPU. |
| `weight_saved_pct` | Percentage reduction in tensor bytes relative to the export with all experts. |
| `mean9` | Equally weighted mean of the nine benchmark scores in the row. |
| `pretrained_mean9` | The same mean for the full pretrained model before distillation. |
| `score_retained_pct` | 100 × `mean9` / `pretrained_mean9`. Above 100%, the export outscored its pretrained model. |
| `sampled_in_training` | Whether training sampled this expert count during distillation. |

## Summary across methods (`means.csv`)

In [means.csv](means.csv), `pretrained_mean9` is the full pretrained model’s nine-benchmark mean before distillation. The five method columns average equally over the eight sampled sizes per model (see [arXiv:2612.37744](https://arxiv.org/abs/2612.37744) for baseline details):

- `frozen_stage1`: Nested-MoE Stage 1 expert ordering before distillation.
- `star_elastic`: Star Elastic baseline from the paper.
- `mose`: MoSE width-slicing baseline from the paper.
- `sandwich_kd`: Sandwich KD multi-budget distillation baseline from the paper.
- `nested_moe`: Nested-MoE after Stage 1 ordering and Stage 2 joint distillation.

For [Qwen4](qwen4/), averaging over the eight sampled sizes gives **64.85** for `nested_moe`; including the seven extra sizes gives **65.21**. `half_score_retained_pct` reports score retention when each layer keeps half its experts.

## GPU placement and exact records

[device-memory.csv](device-memory.csv) reports per-GPU weight estimates for 1, 2, 4 and 8 GPUs: `largest_gpu_gib` is the weight load on the busiest GPU, and `cpu_ngram` indicates whether the Qwen4 or Qwen3.8 n-gram table is mapped on CPU (`cpu_table_gib`). For exact byte counts (including GLM’s `dtype_adjustment_bytes`), run `nmoe memory --json`. See [qwen4/memory.csv](qwen4/memory.csv) for observed Qwen4 TP=2 loads.

For exact calculations, use [tensor bytes](layouts.csv) and [higher-precision scores](../src/nmoe/results.json) (which also preserves the paper’s weight figures in `paper_w`). Why `layouts.csv` carries 24 reference `export_manifest_sha256` entries is explained in [export verification](../docs/VALIDATION.md#verify-an-export).

To regenerate the two main tables from the bundled source records:

```bash
python examples/budget_table.py > results/budgets.csv
python examples/memory_table.py > results/device-memory.csv
```
