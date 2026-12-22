<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/nested-moe-dark.svg">
    <img src="assets/nested-moe.svg" width="440" alt="Nested-MoE — Train once. Export to fit." title="Learning a Model Family Across Memory Budgets from One Pretrained MoE">
  </picture>
</p>
<p align="center">
  <a href="#模型权重">模型权重</a> · <a href="#快速开始">快速开始</a> · <a href="#方法">方法</a> · <a href="#实验结果">实验结果</a> · <a href="docs/TRAINING.zh-CN.md">训练</a> · <a href="docs/INFERENCE.zh-CN.md">部署与推理</a> · <a href="README.md">English</a>
</p>

**Nested-MoE** 让同一个预训练 MoE 模型适配不同的显存预算。联合蒸馏一次后，导出时就能选择每层保留多少个专家。每个词元激活的专家数保持不变。

![一份 Qwen3.5 权重可导出适合不同设备的子模型。右图对比 BF16 权重大小与九项基准测试的平均分。](assets/overview.png)

**Qwen3.5-35B-A3B** 每层的专家数从 256 减至 128 后，BF16 权重从 **65.39 GiB 降至 35.37 GiB**，九项基准测试的平均分达到原模型的 **97.1%**。

<a name="项目动态"></a>

**新模型** · 我们评测了 [Qwen4-35B-A3B](results/qwen4/README.zh-CN.md) 的 15 个尺寸，其中 7 个在训练时从未被抽到。

<a name="方法"></a>

## 🧩 方法

我们先冻结预训练模型的参数，逐层给专家排序。64 专家版取每层排名前 64 的专家，128 专家版在此基础上再保留 64 个。接着进行 125 步联合蒸馏，每步抽取两个不同大小的子模型，更新共享权重。[方法细节](docs/METHODS.zh-CN.md)

![第一阶段逐层给专家排序，第二阶段联合蒸馏两个共享部分专家的子模型。](assets/method.png)

<a name="实验结果"></a>

## 📊 实验结果

**蒸馏前**，我们在论文的七个模型上比较了九种专家排序方法。按八档专家数的平均分计算，Nested-MoE 在其中五个模型上排名第一。

![蒸馏前的专家排序对比。曲线表示九项基准测试的平均分，热图表示 Nested-MoE 的排名。](assets/ordering.png)

**蒸馏后**，在每层保留四分之一专家的条件下，包括 Qwen4 在内的八个模型得分都提高了。Qwen3.5-35B-A3B 每层保留 64 个专家时，九项均分从 **44.9 提升至 60.6**。

<a href="assets/distillation.png">
  <picture>
    <source media="(max-width: 640px)" srcset="assets/distillation-mobile.png">
    <img src="assets/distillation.png" alt="八个模型蒸馏前后的实测曲线。每层保留四分之一专家时，九项均分提高了 1.3 到 17.0 分。菱形标出 Qwen4 额外评测的七个尺寸。">
  </picture>
</a>

<a name="模型权重"></a>

## 🤗 模型权重

**每层专家数减半**后，八个模型的九项均分达到各自原始教师模型的 **93.0%–98.4%**。箭头两侧分别对应蒸馏后保留全部专家和一半专家的版本。

| 模型（Hugging Face） | 每层专家数 | 权重 (GiB) | 得分保留率 |
|---|---:|---:|---:|
| [Qwen3-VL-30B-A3B-Thinking](https://huggingface.co/Transl/Nested-MoE-Qwen3-VL-30B-A3B-Thinking) | 128 → 64 | 57.87 → 30.86 | 93.0% |
| [Qwen3.5-35B-A3B](https://huggingface.co/Transl/Nested-MoE-Qwen3.5-35B-A3B) | 256 → 128 | 65.39 → 35.37 | 97.1% |
| [Qwen3.6-35B-A3B](https://huggingface.co/Transl/Nested-MoE-Qwen3.6-35B-A3B) | 256 → 128 | 65.39 → 35.37 | 97.9% |
| [Qwen4-35B-A3B](https://huggingface.co/Transl/Nested-MoE-Qwen4-35B-A3B) | 256 → 128 | 104.24 → 74.22 | 97.3% |
| [Qwen3.5-122B-A10B](https://huggingface.co/Transl/Nested-MoE-Qwen3.5-122B-A10B) | 256 → 128 | 228.29 → 120.26 | 96.3% |
| [Qwen3.8-Flash-Next](https://huggingface.co/Transl/Nested-MoE-Qwen3.8-Flash-Next) | 512 → 256 | 330.42 → 217.86 | 97.9% |
| [GLM-5.3-Flash](https://huggingface.co/Transl/Nested-MoE-GLM-5.3-Flash) | 288 → 144 | 584.74 → 301.19 | 94.4% |
| [DeepSeek-V4.1-Flash](https://huggingface.co/Transl/Nested-MoE-DeepSeek-V4.1-Flash) | 384 → 192 | 475.24 → 340.69 | 98.4% |

<details>
<summary>各模型可导出的专家数范围和权重大小</summary>

每层专家数可以取范围内的任意整数。两列的下限和上限分别对应最小和最大的导出版本。权重大小不含 KV 缓存和其他运行开销。只有[实际评测过的尺寸](results/budgets.csv)有成绩。

| 模型 | 每层专家数 | 权重大小 (GiB) |
|---|---:|---:|
| Qwen3-VL-30B-A3B-Thinking | 8–128 | 7.23–57.87 |
| Qwen3.5-35B-A3B | 16–256 | 9.11–65.39 |
| Qwen3.6-35B-A3B | 16–256 | 9.11–65.39 |
| Qwen4-35B-A3B | 16–256 | 47.96–104.24 |
| Qwen3.5-122B-A10B | 16–256 | 25.73–228.29 |
| Qwen3.8-Flash-Next | 32–512 | 119.37–330.42 |
| GLM-5.3-Flash | 18–288 | 53.09–584.74 |
| DeepSeek-V4.1-Flash | 24–384 | 222.97–475.24 |

</details>

[推荐导出档位](docs/INFERENCE.zh-CN.md#推荐导出档位) · [显存估算](docs/MEMORY.zh-CN.md) · [71 个实测结果](results/budgets.csv)

<a name="快速开始"></a>

## 🚀 快速开始

下载前先用 `nmoe plan` 选档。这里为权重预留 **24 GiB**，KV 缓存和其他运行开销另算。

```bash
git clone https://github.com/Transl9/Nested-MoE.git
cd Nested-MoE
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install .
nmoe plan --model Qwen3.5-35B-A3B --max-gib 24
```

`nmoe plan` 默认从已评测的档位中选择符合预算的最大一档。本例选中的是每层 **64 个专家**，权重占 **20.36 GiB**。

也可以运行 [CPU 小模型示例](docs/VALIDATION.zh-CN.md#cpu-自检)，无需下载权重就能试跑训练和导出。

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
