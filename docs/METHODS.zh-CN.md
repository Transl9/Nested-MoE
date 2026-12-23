# 逐层给专家排序，一次训练得到多种尺寸

[English](METHODS.md) · [首页](../README.zh-CN.md) · [arXiv:2612.37744](https://arxiv.org/abs/2612.37744)

[论文主实验](../results/means.csv)覆盖七个多模态骨干模型。[Qwen4](../results/qwen4/README.zh-CN.md) 是后续的迁移实验。每份 Nested-MoE 权重保留了全部专家和训练前确定的逐层顺序。只想用模型的读者可以直接看[部署与推理](INFERENCE.zh-CN.md)。

## 从哪里开始

| 任务 | 入口 | 所需输入 |
|---|---|---|
| 查看论文与后续实验结果 | `nmoe plan` | 安装好的软件包 |
| 导出并校验模型 | `nmoe download`、`nmoe export`、`nmoe verify` | 完整 Nested-MoE 权重，或此前导出的更大模型及其校验文件 |
| 运行模型 | `nmoe run` | 通过校验的导出目录。DeepSeek 另需指定版本的参考实现 |
| 比较限制路由与实际导出的结果 | [compare_prefix.py](../examples/compare_prefix.py) | 合成模型，或校验过的完整模型和导出模型 |
| 用原生 Qwen4 模块更新一步 | [recover_qwen4.py](../examples/recover_qwen4.py) | 缩小投影维度的 40 层 Qwen4、随机权重和合成样例 |
| 在 CPU 上跑通排序和联合训练 | [recover.py](../examples/recover.py) | 两个小型路由层和生成的输入 |
| 查看 Qwen4 每步的专家数和学习率 | [qwen4.py](../src/nmoe/training/qwen4.py) | 无需准备数据 |
| 核对 Qwen4 各档均分和分差 | [reproduce.py](../results/qwen4/reproduce.py) | 仓库中的九项基准成绩 |
| 从预训练模型出发做恢复训练 | [nmoe-train](TRAINING.zh-CN.md) | 固定版本的预训练权重、处理器文件和本地图文问题 |
| 选择设备分配方案 | [nmoe memory](MEMORY.zh-CN.md) | 专家数、GPU 数量和可选的运行时预留空间 |

训练支持单进程、复制式数据并行和 FSDP2。多进程训练可用 [torchrun](../examples/train.sh) 启动。想先跑通流程，可以用[四道示例题](../examples/starter.jsonl)。

## 第一步，为完整专家排序

开始时保留全部路由专家。给定某一层当前的输入，先测量原有 top-k 专家各自的贡献，即专家输出乘以它的路由权重。共享专家始终保留，不参与删除代价的计算。

在选定的词元位置上，分别计算专家 `i` 和 `j` 的贡献向量的内积，再把各位置的结果相加，记为 `G[i,j]`。如果已经删除了集合 `D` 中的专家，再删除专家 `e`，平方重建误差的变化量为

```text
G[e,e] + 2 × sum(G[e,j] for j in D).
```

交叉项保留正负号。负交叉项可以降低这次删除的代价，最终误差如何变化取决于整个表达式。算法分别统计所有观测位置、推理与答案的结尾位置，以及用作参照的回答位置。候选专家删除后，结尾位置的归一化能量保留率须不低于参照位置。满足条件的候选中，优先删除全位置代价最低的专家。若没有候选满足条件，优先保留结尾能量最多的方案。并列时按原始专家编号决定。

前面几层减少专家后，后面各层收到的输入也会改变。每次缩到下一个指定档位，都用当前子模型重新收集统计量，按新统计量重算此前的删除过程，再继续筛选。把最终删除顺序反转，就得到保留顺序。代码见[贪心排序](../src/nmoe/ranking/core.py)和 [Qwen4 统计接口](../src/nmoe/ranking/qwen4.py)。

Qwen4 的校准使用 Vision-SR1-47K 中的 300 个样例。按步长 4 采样，共得到 158,026 个位置，其中 390 个是结尾位置。专家顺序在恢复训练前确定。即使选择两个训练档位之间的尺寸，**导出也无需重新校准**。

## 第二步，共享教师回答并保护小模型的正确预测

冻结的完整教师模型为每个问题离线生成一份回答。每步抽取两个不同尺寸的子模型。它们共享参数，看到相同的教师回答前缀。在计入损失的回答词元上，把两路全词表前向 KL 散度相加，再除以这些词元数的两倍。

小模型还要独立生成一次回答，这次生成不计算梯度。验证器需要有效的最终答案和支持的参考答案。验证通过后，针对当前问题，只屏蔽大模型分支对两者共有路由专家权重的直接梯度贡献。输入梯度、路由器梯度、小模型的更新以及大模型独有专家的更新都保留。两路前向损失的数值不变。

- [蒸馏](../src/nmoe/training/distill.py)分块计算 KL 散度，支持词表并行时的归约。
- [恢复训练](../src/nmoe/training/recovery.py)实现权重直接梯度的屏蔽，并给出未分片的 top-k 路由层。
- [答案验证](../src/nmoe/training/reference_verifier.py)按 Qwen4 的控制词元确定最终答案的边界，再按支持的参考答案类型做精确核对。这里的词元编号只适用于该分词器。

下面用一个小型分类任务在 CPU 上跑通两个阶段。示例使用两层网络和合成观测数据，训练 30 步，留出每层 5 个专家的尺寸供测试。它检查统计量刷新、共有专家的梯度屏蔽和不同尺寸之间的嵌套关系。

```bash
python -m pip install '.[research]'
python examples/recover.py
```

### 用 Qwen4 的原生模块跑示例

```bash
python -m pip install '.[infer,vision]'
python examples/recover_qwen4.py
python examples/compare_prefix.py --experts 16 77 128
```

第一个示例使用 Transformers 原生模块，保留 40 个路由层、每层 256 个专家和 top-8 路由，缩小投影维度和词表。[统计模块](../src/nmoe/ranking/native_qwen.py)会随子模型缩小，在采样位置重新计算带符号的专家贡献。[两次反向传播](../src/nmoe/training/native_qwen.py)逐题执行。每个融合专家参数上的钩子只过滤大模型分支即将累加的梯度贡献。[测试](../tests/test_native.py)将结果与两个分支单独计算的梯度进行比较。

在每层分别保留 32 和 128 个专家的两个子模型上更新一步后，示例把各层实际缩到 77 个专家，保存到临时目录，再重新加载并与限制了路由范围的完整模型比较预测。第二个示例用另一份小型 Qwen3.5 权重测试实际的文件导出程序。

合成样例只检查一个预测词元和冻结教师给出的词元是否一致。真实训练使用答案验证器和数据中的参考答案。自行调用 `backward_prompt` 时，需要传入已从计算图分离的教师 logits、未移位的标签序列（提示部分设为 `-100`），以及独立作答的验证结果。累积梯度时传入本次优化步骤中所有问题计入损失的词元总数。这组参考函数要求专家张量未分片，且未开启梯度检查点。小模型只用于验证实现。

<a name="qwen4-怎样抽取问题和训练尺寸"></a>

## Qwen4 的训练计划

运行 `python -m nmoe.training.qwen4 schedule.json`，可以查看 Qwen4 每步抽到的两个专家数（`P` 和 `A`）和学习率（`lr`）。共 125 步，顺序与 [draws.csv](../results/qwen4/draws.csv) 一致。

要按自己的数据生成样本顺序，至少需要 128 条样本。以下两个参数任选其一。

- `--num-examples 1024` 按样本数生成打乱后的索引。将 1024 换成实际样本数。
- `--lengths lengths.json` 还会按序列长度分配任务。文件是一个 JSON 数组，按样本原顺序填写每道题与教师回答合计的词元数。

训练时，视觉编码器、对齐模块、n-gram 表和离散稀疏注意力索引器保持冻结。教师生成、优化器和评测参数见[实验配置](../results/qwen4/recipe.json)。自行训练请参阅[训练指南](TRAINING.zh-CN.md)。

## 导出时怎样裁剪权重

如果每层要保留 `b` 个专家，就取各路由层排序表的前 `b` 个，按原始编号从小到大排列，用同一组编号裁剪专家权重和路由器。每个专家内部的通道保持完整。增大专家数后，紧凑存储使用的新编号可能改变，按原始编号表示的专家集合仍然逐级包含。

导出程序的[布局规则](../src/nmoe/layout.py)支持融合专家张量、逐专家独立张量、路由偏置和量化缩放因子。GLM 保留开头的三个稠密层。DeepSeek 保留独立的 DSpark 分支。[导出测试](../tests/test_export.py)用小型输入检查八种结构。

要比较实际导出的模型与限制到相同专家集合的完整模型，先安装推理依赖，再运行下面的命令。默认示例使用随机权重和较小的投影维度，保留 40 个路由层、每层 256 个专家和 top-8 路由。它在全部 12 个输入位置上比较 logits 和贪心预测，可以离线运行。

```bash
python -m pip install '.[infer,vision]'
python examples/compare_prefix.py
```

换成真实权重时，使用[经过校验的源目录和导出目录](INFERENCE.zh-CN.md#下载与导出)。八个骨干都支持两种配对方式，一种是发布的完整权重及其导出版本，另一种是[自行恢复训练](TRAINING.zh-CN.md)的模型及其导出版本。DeepSeek 按 [CPU 示例](INFERENCE.zh-CN.md#deepseek-v41-flash)传入 `--reference-dir`。它返回最后一个位置的 logits 和所有输入词元的路由结果，其余七个模型返回每个输入位置的 logits。程序依次在 CPU 上执行两次前向计算，需要足以加载完整模型的主存。比较项包括原始路由编号、下一词元预测和 logits。

```bash
python examples/compare_prefix.py --source full/Qwen4-35B-A3B --export exports/M80 \
  --image examples/chart.png --prompt "Which bar is tallest? Answer with A, B or C only."
```

前向比较的结论只适用于指定输入和实现。设备、算子、数据类型和并列处理方式都可能带来数值差异。文件是否完全一致，请另行核对发布校验值。
