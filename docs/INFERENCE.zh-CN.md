# 部署与推理

[English](INFERENCE.md) · [首页](../README.zh-CN.md) · [推荐导出档位](#推荐导出档位) · [按显存选档](#按显存选档) · [下载](#下载与导出) · [推理](#运行示例) · [Python 加载](#在-python-中加载导出模型) · [DeepSeek](#deepseek-v41-flash) · [常见问题](#常见问题)

## 安装

推理请使用 Python 3.11 或更新版本。这些模型依赖的 Transformers 版本不支持 Python 3.10。下载、估算和本地导出也支持 Python 3.10，后两项不依赖第三方软件包。建议使用干净的虚拟环境、64 位操作系统和支持大文件的文件系统。以下命令均在仓库根目录的 POSIX shell 中运行。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[hub]'
nmoe list
```

如需推理，先安装与机器匹配的 [PyTorch](https://pytorch.org/get-started/locally/)，再安装推理依赖（也可一步执行 `python -m pip install '.[deploy]'` 同时安装 `hub`、`infer` 和 `vision`）。

```bash
python -m pip install '.[infer,vision]'
python -m pip check
```

参考测试环境为 Linux、Python 3.11、torch 2.16.0 CPU、torchvision 0.29.2 CPU、Transformers 5.27.1、Accelerate 1.16.0、huggingface_hub 2.8.0 和 safetensors 0.8.0。[依赖版本清单](../requirements/cpu-tested.txt)适用于这套 CPU 环境。使用 GPU 时，需安装相互兼容的 torch 和 torchvision。DeepSeek 原生 GPU 推理另用上游环境。

## 推荐导出档位

**首次导出建议从下表的八档中选。** 每个数字都可以直接传给 `--experts`，表示每个路由层保留的专家数。每个词元激活的专家数保持不变。表中各档都在训练时采样过，并有[九项基准成绩](../results/budgets.csv)。前七个模型来自论文，Qwen4 是后续实验。

| 模型 | 推荐每层保留的专家数 |
|---|---|
| Qwen3-VL-30B-A3B-Thinking | 8, 16, 24, 32, 48, 64, 96, 128 |
| Qwen3.5-35B-A3B | 16, 32, 48, 64, 96, 128, 192, 256 |
| Qwen3.6-35B-A3B | 16, 32, 48, 64, 96, 128, 192, 256 |
| Qwen3.5-122B-A10B | 16, 32, 48, 64, 96, 128, 192, 256 |
| Qwen3.8-Flash-Next | 32, 64, 96, 128, 192, 256, 384, 512 |
| GLM-5.3-Flash | 18, 36, 54, 72, 108, 144, 216, 288 |
| DeepSeek-V4.1-Flash | 24, 48, 72, 96, 144, 192, 288, 384 |
| Qwen4-35B-A3B | 16, 32, 48, 64, 96, 128, 192, 256 |

Qwen3.5-35B-A3B 每层保留 128 个专家时，相比完整导出版本节省 **45.9%** 的权重存储空间，九项基准均分为 70.97，达到预训练模型均分 73.11 的 **97.1%**。`score_retained_pct` 超过 100% 表示该档均分高于预训练模型。[字段说明与精确数据](../results/README.zh-CN.md)

### Qwen4 的七个中间档位

Qwen4 在 125 步训练中共抽取 250 次尺寸。我们从同一份权重直接导出 **24、40、56、80、112、160、224** 这七档，训练时都没有抽到过。导出沿用原有的专家排序，无需重新校准或训练。

![Qwen4 的 15 个实测档位。蓝色圆点是训练时采样的八档，橙色菱形是额外评测的七档。](../assets/qwen4-budgets.zh-CN.png)

**七个中间档位的九项基准均分都落在相邻两个训练档位之间。** 例如每层保留 64、80、96 个专家时，均分依次为 63.04、**66.20**、69.68。图中每个点都来自实际评测。与较小的相邻档位逐项比较，63 组结果中有 54 组上升、2 组持平、7 组下降。[完整结果与复算方法](../results/qwen4/README.zh-CN.md)

## 按显存选档

给 `nmoe plan` 指定 `--max-gib` 后，程序默认在已评测的档位中选择能放下的最大尺寸。Qwen4 的候选范围包括全部 15 个实测档位。若要选择其他整数专家数，可用 `--experts` 指定，或加 `--any-count` 自动选择。未评测尺寸只提供权重体积，成绩显示为 `-`。

表中权重大小保留两位小数，`--max-gib` 默认按精确字节数选档。例如，Qwen3.5-35B-A3B 的 128 专家版表中显示为 35.37 GiB，实际约占 35.37269 GiB，输入 `--max-gib 35.37` 会选中 96 专家版。要直接选定 128 专家版，用 `--experts 128`。

`nmoe` 和 `nmoe-train` 都接受 `nmoe list` 中的完整模型名，如 `Qwen3.5-35B-A3B`，也接受对应的 Hub 仓库名 `Transl/Nested-MoE-Qwen3.5-35B-A3B`。两者指向同一份权重。

八个模型的单卡权重估算见[显存与设备分配](MEMORY.zh-CN.md)。除明确注明单卡实测值的地方外，以下估算都指整个模型的权重体积。

```bash
nmoe plan --model Qwen4-35B-A3B
nmoe plan --model Qwen4-35B-A3B --experts 40 77 80 112 --json
nmoe plan --model Qwen3.5-35B-A3B --max-gib 24
nmoe plan --model Qwen3.5-35B-A3B --max-gib 24 --any-count
nmoe plan --model Qwen4-35B-A3B --max-gib 13 --per-gpu
```

| 已知条件 | 选项 |
|---|---|
| 每个路由层想保留的专家数 | `--experts` 指定可选专家的总数。每个词元仍激活原来的 top-k 个专家。 |
| 能留给权重张量的总空间 | `--max-gib` 在实测档位中选能放下的最大档。加上 `--any-count` 也会考虑没有评测成绩的档位。 |
| Qwen4 评测配置下的单卡权重空间 | `--per-gpu` 只从 Qwen4 实测的单卡加载量中选择，设上限前要给运行时留出空间。 |
| 精确的张量体积或下载量 | `--json` 分别返回张量字节数、下载字节数和最大输入分片的大小。 |

在支持的范围内，总字节数等于固定张量的字节数加上每层专家数乘以一个常数。这个常数是**所有路由层**各增加一个专家及相应路由项的总开销，包含相关缩放因子和偏置。计算依据是权重文件的实际布局。模型效果、峰值内存、吞吐量和延迟需要另外测量。

以 Qwen4 为例，每层保留 80 个专家时，权重张量共 62.97 GiB。评测使用 2 路张量并行并把 n-gram 表放在 CPU 上，实测**每张卡加载模型需 12.94 GiB**。这一数值不含主存、KV 缓存、激活、计算图和其他运行开销，因此空闲显存只有 13 GiB 时仍可能放不下。下面的 `auto` 让 Transformers 自动选择设备映射，默认不会启动张量并行。15 个尺寸的[模型加载量和 KV 缓存分配量](../results/qwen4/memory.csv)分别记录。

## 下载与导出

用 `nmoe download` 从 Hugging Face 下载权重。如果本地已有完整的 Nested-MoE 权重，可以直接运行 `nmoe export`。

**先检查访问权限。** `nmoe download --model Qwen4-35B-A3B --experts 80 --dry-run` 只向 Hub 请求元数据，核对所需的文件名、大小和可用的 LFS 摘要。这一步无法确认内容分发网络能否传完每个文件。正式下载时会逐个核对预先记录的 SHA-256。

**只导出一个尺寸。** 程序逐个读取源分片，边下载边导出，可以节省本地磁盘空间。传输量仍然是 `plan` 显示的完整下载量。

```bash
nmoe download --model Qwen4-35B-A3B --experts 80 --resume --output exports
nmoe verify exports/M80
```

**一次导出多个尺寸。** 先把完整模型下载到本地，之后可以重复用作导出源。每个输出目录都能独立使用。请给输入、所有输出和临时文件留足磁盘空间。

```bash
nmoe download --model Qwen4-35B-A3B --output full/Qwen4-35B-A3B
nmoe verify full/Qwen4-35B-A3B --model Qwen4-35B-A3B
nmoe export --model Qwen4-35B-A3B --source full/Qwen4-35B-A3B --experts 16 40 77 112 --dry-run
nmoe export --model Qwen4-35B-A3B --source full/Qwen4-35B-A3B --experts 16 40 77 112 --output family
nmoe verify family/M77
```

请选择[对应模型](../README.zh-CN.md#模型权重)的完整恢复权重，也可以直接使用[训练程序](TRAINING.zh-CN.md)输出的 `recovered/` 目录。这个目录有自己学到的专家顺序。原始预训练模型的权重不同，即使两个模型的维度相同，也不能混用专家顺序。下载器先确定一次 Hub 版本，只获取当前安装包清单中列出的文件。返回的 JSON 包含实际提交号，复现下载时可把它传给 `--revision`。

- `nmoe verify FOLDER --model ID` 用安装包中的发布清单校验完整源目录，也适用于已有的完整 Hub 快照。Hub 缓存等额外文件会被忽略。
- `nmoe export --dry-run` 只读索引和分片头，不复制张量。本地导出默认信任源文件。用其他工具下载的文件，请先校验源目录。
- `nmoe verify FOLDER` 核对导出模型的专家顺序、索引、形状、文件列表及哈希值。加 `--fast` 会跳过大权重文件的哈希计算。本地导出清单能追溯来源和发现意外损坏，无法为任意第三方权重证明真实性。
- 命令行工具会保留已有的输出。完整下载中断后，重复命令即可复用已完成的文件。若指定 `--experts`，请在**首次运行时**加 `--resume`。同级隐藏目录会保存已完成的输出分片，并记录 Hub 提交号、专家数、顺序和输入文件。重新执行原命令时，程序核对分片头和 SHA-256，只需再下载未完成的输入分片和少量元数据。未启用该选项时，流式导出中断后要从头开始。
- 将临时目录放在可信的文件系统中。Hub 提交号改变后，会开始独立的下载。要续传特定版本，前后使用相同的 `--revision`。如果程序提示记录或分片损坏，请更换输出目录。

每个 `M<count>` 目录包含配置、safetensors 索引与分片、分词器文件、相关声明和 `export_manifest.json`。程序逐层选出排序最靠前的专家，按原始编号排序后紧凑存储，并复制对应路由器行。不同尺寸下的存储位置可能不同，可对照清单中的 `original_expert_ids` 确认专家身份。共享专家、注意力和视觉张量保持不变。

### 从已有版本继续缩小

把较大的 `M<count>` 目录作为源，保留原始 `export_manifest.json` 和同目录下的全部文件。目标必须是同一个模型支持的、**严格更小**的专家数。导出后专家已经紧凑排列，直接取 80 专家版文件的前 40 个槽位通常会选错专家。导出器会逐层将所需的原始编号映射到上一级模型的存储槽位。

```bash
nmoe export --model Qwen4-35B-A3B --source exports/M80 --experts 77 40 --dry-run
nmoe export --model Qwen4-35B-A3B --source exports/M80 --experts 77 40 --output smaller
nmoe verify smaller/M40
```

正式转换前会先校验上一级模型的哈希值，预检查跳过权重哈希计算。请使用新的输出目录，磁盘要能同时容纳两个尺寸。导出后的推理命令与直接导出时相同。若 DeepSeek 已转换为按并行进程存放的文件，请用转换前的通用权重作为导出源。

已有本地完整权重时，可用 [check_nested.py](../examples/check_nested.py) 检查缩小方案，整个过程无需生成新权重。例如 `python examples/check_nested.py --model Qwen4-35B-A3B --source full/Qwen4-35B-A3B --experts 80 77 40 16` 会把每段计划读取的字节区间追溯到原始分片，与直接导出的方案比较。完整扫描见[验证指南](VALIDATION.zh-CN.md#离线检查所有相邻尺寸)。

## 运行示例

安装和导出完成后，生成回答只读取本地文件。主存足够时可以用 CPU 检查正确性，运行速度可能较慢。

```bash
nmoe run --source exports/M80 --device cpu --max-new-tokens 32 \
  --prompt "What is two plus three? Answer with just the number."
nmoe run --source exports/M80 --image examples/chart.png \
  --prompt "Which bar is tallest? Answer with A, B or C only."
```

![三根蓝色柱子，B 柱最高。](../examples/chart.png)

Qwen4 在这两个示例上的预期回答分别为 `5` 和 `B`。它们只检查文字与图片输入能否正常工作。模型效果请看[完整基准成绩](../results/budgets.csv)。

推理使用模型自带的对话模板和贪心解码。Transformers 路径使用 BF16。设备可选 `--device auto`（默认）、`cpu` 或指定设备，如 `cuda:0`。指定 GPU 时要为分配到该设备的权重和运行开销留出显存，选择 CPU 时需要足够的主存。推理过程不会再下载另一份模型。

| 模型 | 使用说明 |
|---|---|
| `Qwen3.5-35B-A3B`、`Qwen3.6-35B-A3B`、`Qwen3.5-122B-A10B` | 使用原生 Qwen3.5 MoE 类。模板支持时可用 `--reasoning` 请求思考。 |
| `Qwen3-VL-30B-A3B-Thinking`、`GLM-5.3-Flash` | 对话模板从思考模式开始。请预留足够的生成词元，如 `--max-new-tokens 512`，让模型能给出最终答案。GLM 默认采用较低的推理强度，开启 `--reasoning` 后使用较高强度。 |
| `Qwen3.8-Flash-Next` | 使用 Qwen4Exp 类和大型 n-gram 表，自动分配设备时要留足主存。另见 [Qwen 商用条款](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/LICENSE)。 |
| `Qwen4-35B-A3B` | 分词器和处理器含 Python 代码，程序会先用安装包里的校验值核对本地代码及分词器、处理器配置，再启用自定义加载程序。 |
| `DeepSeek-V4.1-Flash` | 使用下方的独立流程，保留 FP4 路由专家和原生缩放因子。 |

## 在 Python 中加载导出模型

导出的 `M<count>` 目录保持标准的 Hugging Face Transformers 权重布局，仅更新了 `config.json` 中的路由专家数并紧凑存储对应 safetensors 分片。使用 Transformers 的七个模型可直接从本地目录加载：

```python
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

model_dir = "exports/M64"
processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
model = AutoModelForImageTextToText.from_pretrained(
    model_dir, dtype=torch.bfloat16, device_map="auto", local_files_only=True
).eval()

image = Image.open("examples/chart.png").convert("RGB")
messages = [
    {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": "Which bar is tallest?"}]}
]
batch = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
).to(model.device)
with torch.inference_mode():
    output = model.generate(**batch, do_sample=False, max_new_tokens=64)
reply = output[0, batch["input_ids"].shape[1] :]
print(processor.decode(reply, skip_special_tokens=True))
```

直接集成时需要注意以下架构差异：

- **Qwen4-35B-A3B**：分词器和处理器包含自定义 Python 代码，请先运行 `nmoe verify`（或直接调用会校验哈希的 `nmoe.inference.inputs`），再向 `AutoProcessor` / `AutoTokenizer` 传入 `trust_remote_code=True`。
- **Qwen4 与 Qwen3.8 的 CPU n-gram 映射**：请改用 `from nmoe.mapped import load_mapped, place_mapped` 加载，避免启动时将整张 n-gram 表拼入显存。
- **DeepSeek-V4.1-Flash**：请按下方 [DeepSeek-V4.1-Flash](#deepseek-v41-flash) 流程使用上游转换程序与推理实现。
- **推理服务引擎（vLLM、SGLang 等）**：导出目录保持标准的 safetensors 与更新后的 `config.json` 专家数，适用于支持对应上游模型架构的推理引擎；具体框架的实测启动命令与版本兼容表待独立验证后另行补充。

在 Python 代码中直接调用离线选档、显存估算与导出接口：

```python
from nmoe.catalog import plan
from nmoe.export import export, verify
from nmoe.memory import placement

rows = plan("Qwen3.5-35B-A3B", max_gib=24)
gpu_layout = placement("Qwen4-35B-A3B", 56, gpus=1, mmap_ngram=True)
```

## 在 CPU 上映射权重

在 CPU 上短暂试跑 **Qwen4** 或 **Qwen3.8-Flash-Next** 时，可以加 `--device cpu --mmap-ngram`。程序把磁盘上的 BF16 张量映射到内存，按需从 n-gram 嵌入表的 128 个分块中取行，省去启动时的大规模拼接。模型、分词器、专家数和文件布局不变。操作系统可以回收未被修改的映射页，需要时再从文件读取。使用网络盘时可能较慢。

在仓库根目录安装 `.[hub,infer,vision]`，选择空的输出目录。已有校验通过的导出文件时，跳过下载步骤。以 Qwen4 每层 16 个专家为例，一次导出会读取共 104.25 GiB 的输入。为 **47.96 GiB** 的输出张量、最大 4.56 GiB 的单个输入分片、元数据和缓存预留磁盘空间。

```bash
nmoe download --model Qwen4-35B-A3B --experts 16 --resume --output exports
nmoe verify exports/M16
nmoe run --source exports/M16 --device cpu --mmap-ngram --max-new-tokens 256 \
  --prompt "What is two plus three? Answer with just the number."
nmoe run --source exports/M16 --device cpu --mmap-ngram --max-new-tokens 256 \
  --image examples/chart.png --prompt "Which bar is tallest? Answer with A, B or C only."
```

预期答案为 `5` 和 `B`。建议使用本地磁盘。进程退出前请勿移动或修改文件。开启映射后，`--device auto` 默认也使用 CPU。若要在 GPU 上计算、在 CPU 上查表，使用 `--mmap-ngram --gpus 1`，或按[显存指南](MEMORY.zh-CN.md)选择多卡。该选项适用于 Qwen4 和 Qwen3.8。默认仍用标准加载方式。

### 主存占用实测

下表中每组实测值均为三个独立 Linux 进程的**峰值常驻内存（RSS）中位数，括号内为最小值至最大值**，单位为 GiB。每个进程都加载经过校验的 Qwen4 导出权重，用贪心解码回答一次算术题或上面的图表题。第二列是磁盘上的张量体积。后四列统计到生成结束，包含 Python 进程、依赖库、存活的张量和驻留内存的映射页。

| 专家数 | 张量体积 | 算术题，标准 | 算术题，映射 | 图表题，标准 | 图表题，映射 |
|---:|---:|---:|---:|---:|---:|
| 16 | 47.96 | 57.89 (45.90–70.94) | 8.63 (8.61–8.64) | 74.99 (58.49–76.80) | 10.45 (10.43–10.46) |
| 40 | 53.58 | 53.79 (53.25–73.16) | 12.23 (11.81–12.27) | 71.15 (65.82–72.21) | 15.43 (15.24–15.44) |
| 77 | 62.26 | 71.51 (53.46–76.86) | 15.66 (15.30–15.68) | 70.03 (60.04–74.17) | 13.19 (9.24–21.05) |
| 80 | 62.97 | 61.30 (53.91–68.04) | 15.80 (14.90–15.81) | 73.15 (64.40–76.89) | 18.27 (15.95–21.09) |
| 112 | 70.47 | 66.05 (64.08–76.86) | 11.82 (10.46–15.44) | 76.89 (65.58–76.89) | 15.64 (15.04–15.91) |

峰值常驻内存受实际访问的页面、系统负载、提示、图片、上下文长度和加载方式影响，同一机器上也可能有较大差异。不能据此预测最低主存容量、GPU 用量、吞吐量或长请求的内存开销。减少专家可能影响模型效果。Qwen4 在每层 16 个专家时的[九项基准均分](../results/qwen4/README.zh-CN.md)为 43.08，保留 256 个时为 78.01。

这 60 次测量使用[参考 CPU 环境](../requirements/cpu-tested.txt)。下面每条命令都会启动新进程。复现时每个导出版本各跑三次。标准加载方式可能需要更多主存。主存有限时，只运行开启映射的两条命令。

```bash
export OMP_NUM_THREADS=10 MKL_NUM_THREADS=10 OPENBLAS_NUM_THREADS=1
python examples/measure_cpu.py exports/M16 --mmap-ngram
python examples/measure_cpu.py exports/M16 --mmap-ngram --chart
python examples/measure_cpu.py exports/M16
python examples/measure_cpu.py exports/M16 --chart
```

### 映射会改变输出吗？

[对比脚本](../examples/compare_mapped.py)依次使用两种加载方式，关闭 KV 缓存，在每个输入位置比较全词表 logits、贪心选择的下一词元编号和路由专家编号。命令行工具还分别用两种方式生成回答。Qwen4 每层保留 16、40、77、80、112 个专家时，以及 Qwen3.8 保留 128 个专家时，两种加载方式在两道题上的回答均相同。在 1,718 个位置上，592,640 个路由编号全部一致。426,613,760 个 logits 的最大绝对差为 0。这些结果只覆盖所测 CPU 环境中的两个输入。运行比较需要足够的主存来使用标准加载方式。

```bash
python examples/compare_mapped.py exports/M16
```

## DeepSeek-V4.1-Flash

**大文件下载。** 安装 `.[hub]`，在官方 Hub 上保留 Xet。两个未经裁剪的嵌入分片各约 101.38 GB（94.42 GiB）。对仅支持 HTTP 的镜像，客户端按 256 MiB 分段读取，并要求响应返回匹配的 `206 Partial Content` 和 `Content-Range`。完整下载或启用 `--resume` 的流式下载重试时会复用已完成的整段，重新下载中断的那一段。读取分片内容前会校验完整 SHA-256。若镜像忽略分段请求，请使用启用了 Xet 的官方 Hub。临时目录和导出目录应在同一文件系统上。

在 CPU 上检查时使用 [DeepSeek 上游参考实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6/inference)和 PyTorch 的 CPU 算子，通过内存映射读取权重，按需解包激活的模块。推荐使用快速本地存储。192 专家版的张量体积为 340.69 GiB，另有最大约 94.42 GiB 的输入分片。这条路径用于快速验证生成结果，CPU 与 GPU 的累加顺序可能不同。

```bash
nmoe download --model DeepSeek-V4.1-Flash --experts 192 --resume --output ds
nmoe verify ds/M192
hf download deepseek-ai/DeepSeek-V4.1-Flash \
  inference/config.json inference/model.py inference/vision.py \
  inference/image_processor.py inference/engram.py LICENSE \
  --revision 314113f8a7dadb388215396ba5fbee2c610a04d6 --local-dir deepseek-ref
nmoe run --source ds/M192 --device cpu --reference-dir deepseek-ref/inference \
  --prompt "What is 2+3? Only give the number." --max-new-tokens 8
nmoe run --source ds/M192 --device cpu --reference-dir deepseek-ref/inference \
  --image examples/chart.png --prompt "Which bar is tallest? Answer with A, B or C only." \
  --max-new-tokens 12
```

命令只加载所需的四个固定版本的 Python 文件和配置，使用前逐一校验。请用单进程运行，每次输入一个问题，输入和生成的词元总数不超过 4,096。加载分词器时可能出现 Transformers 无法识别原生模型类型的提示。模型权重由参考加载程序自行处理。

### 原生 GPU 推理

以下命令展示上游框架的配置。CPU 检查无法验证具体的 GPU 拓扑。请先审阅上游代码，单独准备兼容的 CUDA 环境。以下命令下载转换和推理所需的文件。生成配置时只改主干网络的专家数。

```bash
hf download deepseek-ai/DeepSeek-V4.1-Flash \
  inference/config.json inference/model.py inference/vision.py \
  inference/image_processor.py inference/engram.py inference/kernel.py \
  inference/convert.py inference/generate.py inference/requirements.txt \
  encoding/encoding.py LICENSE \
  --revision 314113f8a7dadb388215396ba5fbee2c610a04d6 --local-dir deepseek-ref
python examples/deepseek_config.py --source ds/M192 --reference-dir deepseek-ref/inference \
  --model-parallel 8 --output ds/params-192.json
python -m pip install -r deepseek-ref/inference/requirements.txt
python deepseek-ref/inference/convert.py --hf-ckpt-path ds/M192 \
  --save-path ds/M192-tp8 --model-parallel 8 --expert-dtype fp4 --tokenizer-path ds/M192
torchrun --nproc-per-node 8 deepseek-ref/inference/generate.py \
  --ckpt-path ds/M192-tp8 --config ds/params-192.json --interactive --temperature 0
```

格式转换需要较多主存，还要为各并行进程的文件预留磁盘空间。原生工具分别切分主干和 DSpark 专家。当主干有 192 个专家、DSpark 有 128 个专家、输出有 8 组时，无法均分为 6 份。选择并行度时，请确认所有相关维度都能整除。

### 复算权重布局

假定每卡能给**权重**留出 96 GiB。我们用固定版本的转换程序读取真实 safetensors 形状，分别计算 1、2、4 和 8 路并行时的分配结果。下表列出各配置中单个进程的最大张量体积。转换程序会切分权重、填充查表张量、复制部分张量，并将输出投影转换为 BF16。直接用源模型体积除以卡数会漏掉这些开销。

| 路由专家数 | 原始权重体积 | TP = 4 | TP = 8 | 按实际形状估算的最小并行度（每卡 96 GiB） |
|---:|---:|---:|---:|---:|
| 384 | 475.24 GiB | 121.70 GiB | 62.55 GiB | 8 |
| 192 | 340.69 GiB | 88.00 GiB | 45.67 GiB | 4 |

这里使用 **meta 张量**计算形状，没有在 GPU 上分配或实测模型。缓冲区、激活、KV 缓存、其他运行时分配和请求本身都可能占用额外显存。详见[精确字节数](../results/deepseek-placements.json)。

已有完整 DeepSeek-V4.1-Flash 权重和上述参考目录时，可用以下命令复算，无需再保存一份权重。

~~~bash
python examples/deepseek_layout.py --source full/DeepSeek-V4.1-Flash --reference-dir deepseek-ref/inference \
  --experts 384 192 --model-parallel 8 4 2 1
~~~

## 常见问题

| 现象 | 处理方法 |
|---|---|
| 无访问权限或版本不匹配 | 检查仓库、版本是否可访问，核对代码与权重版本。需要登录时可用 [Hub 官方客户端](https://huggingface.co/docs/huggingface_hub/en/guides/download)。 |
| 专家顺序、架构或校验值不符 | 检查模型名和源目录，各版本分开存放。从指定版本重新获取损坏文件，再做校验。 |
| 下载时磁盘不足 | 查看 `nmoe plan --model ID --json`。为输出、最大临时分片、元数据和缓存留出空间。完整下载和流式下载的恢复方式不同。 |
| 设备内存不足 | 缩短输入、限制生成长度或减少专家数。核算固定张量、输入分辨率、并行方式和 KV 缓存的开销。 |
| 回答不完整 | 增大 `--max-new-tokens`。程序拒绝只包含思考过程的结果。启用 `--reasoning` 后可能需要生成更多词元。 |
| 可选的加速算子不可用 | CPU 可以回退到较慢的 PyTorch 实现。仅凭算子回退警告无法判断张量是否缺失。 |
| Transformers 提示无法识别 `deepseek_v41` | 单独用 Transformers 5.27.1 加载分词器时也会出现这一警告。CPU 推理使用指定版本的 DeepSeek Transformer。请检查导出文件和命令退出状态。缺少张量、校验失败或生成失败仍需排查。 |
| 拒绝加载自定义代码 | 恢复为指定版本的分词器或参考文件，保留代码校验。 |
