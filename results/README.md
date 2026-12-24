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

[means.csv](means.csv) averages each method over the eight sampled sizes per model. For [Qwen4](qwen4/), this gives **64.85** for Nested-MoE. Including the seven extra sizes gives **65.21**. `half_score_retained_pct` reports score retention when each layer keeps half its experts.

For exact calculations, use [tensor bytes](layouts.csv) and [higher-precision scores](../src/nmoe/results.json). The latter also preserves the paper’s weight figures in `paper_w`. For GPU memory, see [placement estimates](device-memory.csv) and [measured Qwen4 loads](qwen4/memory.csv).
