# 从预训练模型开始训练 Nested-MoE

[English](TRAINING.md) · [首页](../README.zh-CN.md) · [推理显存](MEMORY.zh-CN.md) · [训练显存](#训练显存与存储) · [下载与推理](INFERENCE.zh-CN.md) · [方法](METHODS.zh-CN.md)

只做推理可以直接看[快速开始](../README.zh-CN.md#快速开始)。权重中已附上每层的专家顺序，导出时无需重新训练或校准。

自行训练时，请准备预训练权重和图文问答数据。想先跑通流程，可以用仓库里的四道示例题。

<a name="先在-cpu-上检查流程"></a>

## 安装与自检

建议使用 Python 3.11 或 3.12。在独立环境中安装与设备匹配的 PyTorch 和 torchvision，然后在仓库根目录运行以下命令。[CPU 测试环境](../requirements/cpu-tested.txt)

```bash
python -m pip install '.[train,test]'
python -m pytest -q tests/test_training_workflow.py
```

第二条命令可选。它在 CPU 上用小型 Qwen3.5 检查专家排序、训练和导出，无需下载权重。[自检说明与扩展测试](VALIDATION.zh-CN.md#cpu-自检)

## 准备图文问题

每行一个 JSON 对象，整个文件用 UTF-8 编码。参见[四道示例题](../examples/starter.jsonl)和[配图](../examples/chart.png)。如果图放在问题文件旁边，可以这样写。

```json
{"question":"<image>\n哪根柱子最高？\nA. 左边\nB. 中间\nC. 右边","images":["chart.png"],"reference":"B"}
```

`question` 里每出现一个 `<image>`，就按顺序取 `images` 中的一张图。支持多图。图片使用相对路径，放在 JSONL 所在目录或其子目录。程序拒绝远程网址、绝对路径和越界的软链接。问题只写用户内容，会话模板由对应模型的处理器添加。

`reference` 是可选的答案字符串，只交给校验器，不会发给模型。校验器支持数值、简单分数，以及题干明确列出的 A 到 D 选项。只有小模型正常结束、推理结束标记完整、最终答案能唯一解析且与参考答案一致，程序才保护两个尺寸共享的专家。缺少答案、格式不支持或生成被截断时，两个尺寸都照常蒸馏。

默认使用前 300 条问题和对应教师回答排序，样本不够时取全部。若有独立校准集，在 `prepare` 或 `all` 时加 `--calibration-data calibration.jsonl`。图文格式相同，把 `reference` 换成 `response`。这里填写模型开始思考后的续写内容，例如 `"中间的柱子最高。</think>\nB"`。保留一个 `</think>`，程序会补上结束词元。校准和训练都应避开评测题。

工作目录里会有图像张量、参考答案、教师回答、隐藏状态和优化器快照。建议放在仓库外的私有目录，分布式运行时让各个节点都能访问。

## 分清两个输入目录

| 参数 | 指向的内容 | 缺省行为 |
|---|---|---|
| `--base` | 原始预训练模型，包含分片、索引和配置 | 必须指定本地目录，或显式改用 `--download-base` 获取固定版本 |
| `--assets` | 对应的 Nested-MoE 配套文件。两个 Qwen3.5 模型也可直接用下表中的原始底模目录 | 从对应的 Nested-MoE 仓库获取配置、分词器、模板等小文件 |
| `--reference-dir` | 仅 DeepSeek 需要，指向上游 `inference/` | 缺省时获取指定版本的参考实现 |

### 预训练模型清单

`--model` 使用第一列的完整名称。点击模型名可以查看训练所用的上游版本。

| 预训练模型（`--model`） | 每层路由专家数 | 每个词元激活的专家数 |
|---|---:|---:|
| [Qwen3-VL-30B-A3B-Thinking](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Thinking/tree/d0ed0380729be07a546fdefafbb4fe411f341e92) | 128 | 8 |
| [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/tree/2508b2437e382c605eb0fc52b83f5545960f6b4a) | 256 | 8 |
| [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/tree/345d467b117d1fd5eda9b879a5988de9ae5f47a7) | 256 | 8 |
| [Qwen3.5-122B-A10B](https://huggingface.co/Qwen/Qwen3.5-122B-A10B/tree/dc4d348443bc740c68e2d77492492c11606384d5) | 256 | 8 |
| [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/812d96e10a0dd82b69d749e68693698cf6c36daa) | 512 | 10 |
| [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash/tree/46a050bec13002ad29ee795c16e61cf4fa3c4a9c) | 288 | 8 |
| [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6) | 384 | 6 |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920) | 256 | 8 |

每份底模都有[固定版本和逐文件校验值](../src/nmoe/training/bases.json)。Qwen4 采用上游更新 MTP 权重之前的 `849378c8db0d4537b7c6731738147378729d8920`。分片不匹配时先检查版本。Qwen4 的自定义处理器也会先校验再加载。

**Qwen3.5-35B-A3B 和 Qwen3.5-122B-A10B** 可以直接用上表指定的原始快照。把 `--assets` 和 `--base` 指向同一目录即可。程序只在工作目录里生成适配后的配置，并按发布清单逐个校验文件。其余六个模型需要对应的 Nested-MoE 配套文件。用 `--assets` 指定本地目录，或省略该参数，让程序从[模型仓库](../README.zh-CN.md#模型权重)只下载所需文件。

### 只试数据准备

如果已有上表指定的 Qwen3.5-35B 底模，把 `BASE` 设为它的路径，跳过 `hf download` 即可。下面的命令只下载约 22 MiB 的分词器、模板等文件，随后处理四道图表题。处理成功后，`runs/prepare/inputs/rows.json` 中应有四条记录。再次运行请换用新目录，或加 `--resume`。

```bash
BASE=models/Qwen3.5-35B-A3B
hf download Qwen/Qwen3.5-35B-A3B config.json generation_config.json \
  tokenizer.json tokenizer_config.json vocab.json merges.txt chat_template.jinja \
  preprocessor_config.json video_preprocessor_config.json LICENSE \
  --revision 2508b2437e382c605eb0fc52b83f5545960f6b4a --local-dir "$BASE"
nmoe-train prepare --model Qwen3.5-35B-A3B --assets "$BASE" \
  --data examples/starter.jsonl --work-dir runs/prepare --device cpu
```

完整训练还需要原始权重。若只下载了上面的小文件，请保留 `BASE` 的当前值，跳过下例首行，把 `--base "$BASE"` 换成 `--download-base`。完整模型的下载量可能达到数百 GB。离线运行时请先备齐所需文件，显式传入本地路径并设置 `HF_HUB_OFFLINE=1`。

## 用完整权重走一次训练和导出

下例用完整的 Qwen3.5-35B 做一次更新，再导出每层保留 77 个专家的版本。我们在 CPU 上运行时，进程峰值内存约为 132 GiB。请将 `BASE` 改为包含全部底模分片和配套文件的目录，并为训练和导出另留至少 90 GiB 磁盘空间。

```bash
BASE=/models/Qwen3.5-35B-A3B
ASSETS="$BASE"
WORK=runs/chart
nmoe-train all --model Qwen3.5-35B-A3B --base "$BASE" --assets "$ASSETS" \
  --data examples/starter.jsonl --work-dir "$WORK" --device cpu \
  --limit 1 --batch-size 1 --steps 1 --fixed-lr 0.000016 --cpu-one-step \
  --teacher-tokens 2048 --probe-tokens 1024 --context 4096 --chunk 64 \
  --calibration-rows 1 --stride 1
nmoe verify "$WORK/recovered"
nmoe export --model Qwen3.5-35B-A3B --source "$WORK/recovered" --experts 77 --output "$WORK/exports"
nmoe verify "$WORK/exports/M77"
nmoe run --source "$WORK/exports/M77" --device cpu --image examples/chart.png \
  --prompt "Which bar is tallest? Answer with A, B or C only." --max-new-tokens 128
```

`--cpu-one-step` 只用于单进程 CPU 的一次更新。它以 BF16 保存主要权重和梯度，做全局梯度裁剪后分块执行 FP32 AdamW，随后丢弃动量。常规多步训练保留 FP32 主权重和优化器状态。默认学习率日程第一步为零，所以只跑一步时要指定非零 `--fixed-lr`。

换成 Qwen4 时，把两处 `--model Qwen3.5-35B-A3B` 改为 `--model Qwen4-35B-A3B`，将 `BASE` 指向上表指定的 Qwen4 底模，将 `ASSETS` 指向对应的 Nested-MoE 配套文件目录，给 `WORK` 指定新目录。教师和探测回答长度上限改用 `--teacher-tokens 3072 --probe-tokens 2048`，推理命令补上 `--mmap-ngram`。

**核对导出结果。** 脚本依次加载完整模型和导出模型，逐层比较专家编号，再核对每个位置的贪心预测和 logits。去掉 `--image` 和 `--prompt` 可以改测算术题。

```bash
python examples/compare_prefix.py --source "$WORK/recovered" --export "$WORK/exports/M77" \
  --match-router-shape --image examples/chart.png --prompt "Which bar is tallest? Answer with A, B or C only."
```

在这两个示例中，`--match-router-shape` 让完整模型保留全部专家，但只用路由矩阵中选出的 77 行计算分数。这样，两边的矩阵尺寸相同，更容易核对导出结果。默认模式会先算出 256 个分数再取 77 个，BF16 舍入误差可能改变路由选择。

这里选的 77 不在原来的八个训练档位里。`recovered/` 保存这次新学到的逐层顺序和校验清单，导出时会自动使用。继续缩小时，将 `--source` 指向完好的大版本目录，目标专家数要更小。请随模型保留清单和 `expert_order.json`。

## 用 torchrun 做分布式训练

下面的示例在一台机器上启动八个进程，分别用 `--data` 和 `--calibration-data` 指定训练和校准数据。启动前请先核对可用内存。

全局批大小（`--batch-size`）不能超过训练样本数，且必须能被进程总数整除。每个进程逐题处理，损失按所有进程中教师回答的词元总数归一化。

```bash
NPROC_PER_NODE=8 bash examples/train.sh all \
  --model Qwen3.5-35B-A3B --base "$BASE" --assets "$ASSETS" \
  --data /datasets/my-images/questions.jsonl --work-dir runs/my-model \
  --calibration-data /datasets/my-images/calibration.jsonl --calibration-rows 300 \
  --batch-size 128 --steps 125 --device cuda --dtype bfloat16 --save-every 25
```

[启动脚本](../examples/train.sh)使用 FSDP2，按解码层、词嵌入和输出头切分参数。显存较紧而主存充足时可加 `--cpu-offload`。只有在每个进程都放得下完整模型和优化器时才用 `STRATEGY=replicated`。视觉模块保持冻结。默认使用原生 eager 注意力。支持 SDPA 的模型可以设置 `--attention sdpa`，DeepSeek 使用专用注意力实现。

### 双机训练

在两台机器上运行下面的命令。将 `MASTER_ADDR` 换成第一台机器的主机名，两台机器使用相同的端口、输入路径和共享工作目录。第一台机器设 `NODE_RANK=0`，第二台改为 `NODE_RANK=1`。

```bash
export MASTER_ADDR=training-node-0
export MASTER_PORT=29500
export NODE_RANK=0
NNODES=2 NPROC_PER_NODE=8 bash examples/train.sh all \
  --model Qwen3.5-35B-A3B --base "$BASE" --assets "$ASSETS" \
  --data /datasets/my-images/questions.jsonl --work-dir /shared/runs/my-model \
  --batch-size 128 --steps 125 --device cuda --dtype bfloat16 --save-every 25
```

## 分阶段运行与断点恢复

也可以把 `all` 依次换成下表的阶段名，其他参数保持一致。单步诊断专用的 `--cpu-one-step` 只传给 `fit`。

| 阶段 | 检查文件 | 重点 |
|---|---|---|
| `prepare` | `inputs/rows.json` | 图像数量、输入长度 |
| `teacher` | `teacher/rows.json` | 教师回答长度、是否正常结束 |
| `rank` | `order.json`、`ranking/` | 每层专家排列、每轮的结尾位置统计 |
| `fit` | `history.json`、`recovered/` | 抽中的两个尺寸、学习率、损失、梯度范数、通过验证的题数 |

默认 `--order rank` 在每次缩到下一个档位时重新估计专家贡献。少量样本可加 `--stride 1`，避免采样错过结尾位置。若使用完全相同的预训练版本，并希望直接沿用发布的专家顺序，可指定 `--order release`，跳过排序。

`--save-every 25` 每 25 步保存一次快照。想在指定步暂停，可用 `--stop-after 25`。恢复时删除 `--stop-after`，在原命令后加 `--resume`。保持训练参数、进程数、并行策略和输入不变。没有已完成的训练快照时，可以复用已完成的数据准备、教师回答和排序，训练会从第一步开始。

## 训练显存与存储

[推理显存表](MEMORY.zh-CN.md)只统计推理权重。训练时，FP32 主权重、梯度和 AdamW 的两份动量合计约需 16 字节/可训练参数。该实现中的 Qwen3.5-35B-A3B 有 34,660,610,688 个可训练参数，光这四项就要 **516.5 GiB**。理想均分给八个进程后，每个进程约需 64.6 GiB。还要给冻结模块、通信缓冲区、激活和临时张量留空间。

每个训练快照都包含 FP32 参数和两份 FP32 动量。磁盘还需容纳底模、处理后的图像、教师缓存、恢复后的完整模型和导出文件。教师的 BF16 隐状态约占 `2 × hidden_size × response_tokens` 字节。默认启用激活检查点。减小 `--chunk` 可以降低计算全词表 KL 散度时的内存峰值。若要缩短输入和生成长度，请同时检查 `--context`、`--teacher-tokens` 和 `--probe-tokens`，确认关键内容未被截断。

## 实现与验证

[训练代码](../src/nmoe/training/pipeline.py)支持单进程和 FSDP2。两个尺寸共享教师回答，两路前向 KL 散度相加后，除以全局教师回答词元数的两倍。小模型独立作答且验证正确时，大模型分支暂停对两者共有专家权重的直接梯度更新，路由器和输入梯度仍正常计算。

Qwen3.8 和 Qwen4 把冻结的 n-gram 表放在主存中。GLM 训练前会展开原有的 FP8 权重块。DeepSeek 使用固定版本的上游模块、可求导的预填充计算、展开的投影矩阵和冻结的 Engram 查表操作。写回时沿用底模的缩放因子恢复 FP4 专家权重，重新计算 FP8 投影的缩放因子，并保留辅助预测模块。这些适配和分布式运行方式可能让结果与论文实验略有差异。

[验证记录](VALIDATION.zh-CN.md)区分了真实权重推理、完整模型单步验证和缩小网络的流程测试。换数据或重新采样后，应单独评测新模型。
