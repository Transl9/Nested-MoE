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

[means.csv](means.csv) 中各方法的得分按每个模型训练时抽到的八档等权平均。[Qwen4](qwen4/README.zh-CN.md) 的 Nested-MoE 八档均分为 **64.85**，算上额外评测的七档后为 **65.21**。`half_score_retained_pct` 单独报告每层保留一半专家时的得分保留率。

复算请用[精确字节数](layouts.csv)和[高精度成绩](../src/nmoe/results.json)。后者的 `paper_w` 保留了论文报告的权重大小。单卡显存见[不同部署配置的估算](device-memory.csv)和 [Qwen4 加载实测值](qwen4/memory.csv)。
