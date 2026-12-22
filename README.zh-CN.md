<h1 align="center">Nested-MoE</h1>
<p align="center"><strong>Learning a Model Family Across Memory Budgets from One Pretrained MoE</strong></p>
<p align="center">
  <a href="#模型权重">模型权重</a> · <a href="#快速开始">快速开始</a> · <a href="docs/TRAINING.zh-CN.md">训练</a> · <a href="docs/INFERENCE.zh-CN.md">部署与推理</a> · <a href="README.md">English</a>
</p>

**用 Nested-MoE 训练一次，就能从同一个预训练 MoE 模型中导出不同大小的子模型。** 导出时，你可以根据可用显存决定每层保留多少个专家。每个词元激活的专家数不变。

![同一份 Qwen3.5 权重可导出多个子模型。右图对比各版本的 BF16 权重大小和九项基准测试的平均分。](assets/overview.png)

**Qwen3.5-35B-A3B** 每层原有 256 个专家。只保留 128 个后，BF16 权重从 **65.39 GiB 减至 35.37 GiB**，九项基准测试的平均分仍达到原模型的 **97.1%**。

<a name="项目动态"></a>

## 📰 项目动态

🔥 除了论文中的七个模型，Nested-MoE 现在也支持 **[Qwen4-35B-A3B](results/qwen4/README.zh-CN.md)**。

<a name="方法"></a>

## 🧩 方法

我们先冻结预训练模型的参数，逐层给专家排序。以 Qwen3.5 为例，128 专家版保留每层的前 128 个专家，64 专家版只取其中的前 64 个。

随后进行 125 步联合蒸馏。每步抽取两个不同大小的子模型一起训练，更新共享权重。[方法细节](docs/METHODS.zh-CN.md)

![左图是逐层专家排序，右图是两个嵌套子模型的联合蒸馏。](assets/method.png)

**蒸馏前**，我们在七个模型上比较了九种专家排序方法。按八档预算的平均分计算，Nested-MoE 在其中五个模型上排名第一。

![七个模型的排序结果。右下角的热图对比 Nested-MoE 和八种剪枝方法在各档预算下的排名。](assets/ordering.png)

<a name="模型权重"></a>

## 🤗 模型权重

点击模型名可打开对应的 Hugging Face 仓库。下载权重前，先用 [`nmoe plan`](#快速开始) 按显存预算选择导出尺寸。

| 模型 | 每层专家数 | 权重大小 (GiB) | 得分保留率 |
|---|---:|---:|---:|
| [Qwen3-VL-30B-A3B-Thinking](https://huggingface.co/Transl/Nested-MoE-Qwen3-VL-30B-A3B-Thinking) | 8–128 | 57.87 → 30.86 | 93.0% |
| [Qwen3.5-35B-A3B](https://huggingface.co/Transl/Nested-MoE-Qwen3.5-35B-A3B) | 16–256 | 65.39 → 35.37 | 97.1% |
| [Qwen3.6-35B-A3B](https://huggingface.co/Transl/Nested-MoE-Qwen3.6-35B-A3B) | 16–256 | 65.39 → 35.37 | 97.9% |
| [Qwen3.5-122B-A10B](https://huggingface.co/Transl/Nested-MoE-Qwen3.5-122B-A10B) | 16–256 | 228.29 → 120.26 | 96.3% |
| [Qwen3.8-Flash-Next](https://huggingface.co/Transl/Nested-MoE-Qwen3.8-Flash-Next) | 32–512 | 330.42 → 217.86 | 97.9% |
| [GLM-5.3-Flash](https://huggingface.co/Transl/Nested-MoE-GLM-5.3-Flash) | 18–288 | 584.74 → 301.19 | 94.4% |
| [DeepSeek-V4.1-Flash](https://huggingface.co/Transl/Nested-MoE-DeepSeek-V4.1-Flash) | 24–384 | 475.24 → 340.69 | 98.4% |
| [Qwen4-35B-A3B](https://huggingface.co/Transl/Nested-MoE-Qwen4-35B-A3B) | 16–256 | 104.24 → 74.22 | 97.3% |

每层专家数可取表中范围内的任意整数。箭头两侧分别是**蒸馏后**保留全部专家和一半专家时的权重大小。得分保留率表示专家数减半后，九项基准测试的平均分相当于原始教师模型的百分之几。

[推荐导出档位](docs/INFERENCE.zh-CN.md#推荐导出档位) · [显存估算](docs/MEMORY.zh-CN.md) · [完整成绩](results/budgets.csv)

<a name="快速开始"></a>

## 🚀 快速开始

先用 Python 3.11 选档，无需下载权重。假设为模型权重预留 **24 GiB**，KV 缓存和其他运行开销另算。

```bash
git clone https://github.com/Transl9/Nested-MoE.git
cd Nested-MoE
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install .
nmoe plan --model Qwen3.5-35B-A3B --max-gib 24
```

`nmoe plan` 默认从已评测的档位中选择符合预算的最大一档。本例选中的是每层 **64 个专家**，权重占 **20.36 GiB**。

现在就可以运行 `python results/qwen4/reproduce.py`，复算[七个中间档位的成绩](results/qwen4/README.zh-CN.md)。想试跑训练和导出，可先用 [CPU 小模型示例](docs/VALIDATION.zh-CN.md#cpu-自检)。

导出 64 专家版，用示例图表试跑一次。首次导出会逐个读取完整模型的所有分片，共需下载 65.41 GiB。

```bash
python -m pip install '.[hub,infer,vision]'
nmoe download --model Qwen3.5-35B-A3B \
  --experts 64 --resume --output exports
nmoe run --source exports/M64 --image examples/chart.png \
  --prompt "Which bar is tallest? Answer with A, B or C only."
```

模型应回答 `B`。如果显存更小，可以直接从 64 专家版导出 32 专家版，无需重新下载或训练。

```bash
nmoe export --model Qwen3.5-35B-A3B \
  --source exports/M64 --experts 32 --output exports
```

[训练指南](docs/TRAINING.zh-CN.md)介绍如何用自己的数据给专家排序、蒸馏并导出模型。本地权重的使用方法、断点续传和 DeepSeek 参考实现见[部署与推理](docs/INFERENCE.zh-CN.md)。

<a name="许可"></a>

## 📄 许可

本项目的原创代码采用 [Apache-2.0](LICENSE) 许可证。第三方代码见 [NOTICE](NOTICE)。模型权重、专家排序结果和数据集各有使用条款。Qwen3.8-Flash-Next 适用 [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/LICENSE)，部分商业用途需要另行授权。
