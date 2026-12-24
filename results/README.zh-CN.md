# 权重节省比例与基准成绩

[English](README.md) · [全部 71 个结果](budgets.csv) · [部署与推理](../docs/INFERENCE.zh-CN.md)

Qwen3.5-35B-A3B 每层保留 256 个专家中的 **128 个**时，权重从 65.39 GiB 降至 35.37 GiB，**减少 45.9%**。九项基准均分为 70.97，达到预训练模型均分 73.11 的 **97.1%**。

[budgets.csv](budgets.csv) 每行对应一个模型和一种导出尺寸。`experts` 表示每个路由层保留的专家数。

| 字段 | 含义 |
|---|---|
| `weight_gib` | 导出的全部权重张量大小，包含放在 CPU 上的查找表。 |
| `weight_saved_pct` | 相对保留全部专家的版本，权重体积减少的百分比，按精确字节数计算。 |
| `mean9` | 该行九项基准成绩的等权平均分。 |
| `pretrained_mean9` | 蒸馏前完整预训练模型在同样九项基准上的等权平均分。 |
| `score_retained_pct` | 100 × `mean9` / `pretrained_mean9`。超过 100% 表示导出模型的均分高于预训练模型。 |
| `sampled_in_training` | 蒸馏训练时是否抽到过这个专家数。 |

## 各方法汇总（`means.csv`）

在 [means.csv](means.csv) 中，`pretrained_mean9` 为蒸馏前完整预训练模型的九项基准均分；其余五个方法列均按每个模型训练时抽到的八档等权平均（各基线实现细节见论文 [arXiv:2612.37744](https://arxiv.org/abs/2612.37744)）：

- `frozen_stage1`：仅做 Nested-MoE 第一阶段专家排序、未蒸馏。
- `star_elastic`：论文中的 Star Elastic 基线。
- `mose`：论文中的 MoSE 宽度切片基线。
- `sandwich_kd`：论文中的 Sandwich KD 多预算蒸馏基线。
- `nested_moe`：第一阶段专家排序加第二阶段联合蒸馏。

[Qwen4](qwen4/README.zh-CN.md) 的 `nested_moe` 八档均分为 **64.85**，算上额外评测的七档后为 **65.21**。`half_score_retained_pct` 单独报告每层保留一半专家时的得分保留率。

## 单卡显存估算与精确记录

[device-memory.csv](device-memory.csv) 列出 1、2、4、8 卡的静态权重显存估算：`largest_gpu_gib` 为占用最高那张 GPU 的权重体积，`cpu_ngram` 标记是否将 Qwen4 或 Qwen3.8 的 n-gram 表放到主存（`cpu_table_gib`）。如需精确字节数（含 GLM 的 `dtype_adjustment_bytes`），运行 `nmoe memory --json`。Qwen4 在 2 路张量并行下的加载实测值见 [qwen4/memory.csv](qwen4/memory.csv)。

复算请用[精确字节数](layouts.csv)和[高精度成绩](../src/nmoe/results.json)（后者的 `paper_w` 保留了论文报告的权重大小）。`layouts.csv` 中 24 个参考 `export_manifest_sha256` 的说明见[校验导出文件](../docs/VALIDATION.zh-CN.md#校验导出文件)。

从内置原始记录重新生成两张主表：

```bash
python examples/budget_table.py > results/budgets.csv
python examples/memory_table.py > results/device-memory.csv
```
