<p align="center">
  <a href="https://transl9.github.io/Nested-MoE/?lang=zh">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/nested-moe-dark.svg">
      <img src="assets/nested-moe.svg" width="405" alt="Nested-MoE" title="Learning a Model Family Across Memory Budgets from One Pretrained MoE">
    </picture>
  </a>
</p>
<p align="center">
  <strong><a href="https://arxiv.org/abs/2612.37744">arXiv:2612.37744</a> · <a href="https://transl9.github.io/Nested-MoE/?lang=zh">项目主页</a> · <a href="https://huggingface.co/collections/Transl/nested-moe">模型集合</a> · <a href="#引用">引用</a></strong>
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

**蒸馏前**，我们在论文的七个模型上比较了九种专家排序方法。按八档专家数的平均分计算，Nested-MoE 在其中**五个模型上排名第一**。Qwen4 只评测了 Nested-MoE。

<p align="center">
  <a href="assets/ordering.png">
    <picture>
      <source media="(max-width: 640px)" srcset="assets/ordering-mobile.png">
      <img src="assets/ordering.png" alt="每个模型展示八档专家数下的蒸馏前成绩。Nested-MoE 在五个模型上平均分最高，NAEE 和 RAZOR 分别在 Qwen3.8 和 GLM 上领先。Qwen4 仅展示 Nested-MoE。">
    </picture>
  </a>
</p>

**蒸馏后**，在每层保留**四分之一专家**的条件下，八个模型的成绩均有提高。Qwen3.5-35B-A3B 每层保留 64 个专家时，九项均分从 **44.9 提升至 60.6**。每层保留**一半专家**时，八个模型的九项均分达到各自原始教师模型的 **93.0%–98.4%**。

<p align="center">
  <a href="assets/distillation.png">
    <picture>
      <source media="(max-width: 640px)" srcset="assets/distillation-mobile.png">
      <img src="assets/distillation.png" alt="八个模型分别在相同的八档专家数下对比蒸馏前后的九项均分。每层保留四分之一专家时，均分提高 1.3 到 17.0 分。">
    </picture>
  </a>
</p>

<a name="模型权重"></a>

## 🤗 模型权重

表中只统计每个 MoE 层的路由专家。导出时，保留数量可取范围内的任意整数。[权重显存](results/device-memory.csv)按全部权重加载到单张 GPU 估算，KV 缓存和其他运行开销另计。GLM 加载时会转换部分层的精度，DeepSeek 原生转换会带来布局填充，因此这两行与 [budgets.csv](results/budgets.csv) 中的磁盘权重体积略有差异。

| 模型（Hugging Face） | 每层专家总数 | 可选范围 | 权重显存 (GiB) |
|---|---:|---:|---:|
| [Qwen3-VL-30B-A3B-Thinking](https://huggingface.co/Transl/Nested-MoE-Qwen3-VL-30B-A3B-Thinking) | 128 | 8–128 | 7.23–57.87 |
| [Qwen3.5-35B-A3B](https://huggingface.co/Transl/Nested-MoE-Qwen3.5-35B-A3B) | 256 | 16–256 | 9.11–65.39 |
| [Qwen3.6-35B-A3B](https://huggingface.co/Transl/Nested-MoE-Qwen3.6-35B-A3B) | 256 | 16–256 | 9.11–65.39 |
| [Qwen4-35B-A3B](https://huggingface.co/Transl/Nested-MoE-Qwen4-35B-A3B) | 256 | 16–256 | 47.96–104.24 |
| [Qwen3.5-122B-A10B](https://huggingface.co/Transl/Nested-MoE-Qwen3.5-122B-A10B) | 256 | 16–256 | 25.73–228.29 |
| [Qwen3.8-Flash-Next](https://huggingface.co/Transl/Nested-MoE-Qwen3.8-Flash-Next) | 512 | 32–512 | 119.37–330.42 |
| [GLM-5.3-Flash](https://huggingface.co/Transl/Nested-MoE-GLM-5.3-Flash) | 288 | 18–288 | 53.03–584.77 |
| [DeepSeek-V4.1-Flash](https://huggingface.co/Transl/Nested-MoE-DeepSeek-V4.1-Flash) | 384 | 24–384 | 224.31–476.58 |

> **显存较小的 GPU？** 使用 `--mmap-ngram` 时，Qwen4-35B-A3B 的单卡权重显存估算从 **9.81 GiB** 起（n-gram 表占 38.15 GiB 主存），Qwen3.8-Flash-Next 从 **24.00 GiB** 起（占 95.37 GiB 主存）。实际推理需另留 KV 缓存和运行时显存。[按单卡显存选档 →](docs/MEMORY.zh-CN.md)

[推荐导出档位](docs/INFERENCE.zh-CN.md#推荐导出档位) · [显存估算](docs/MEMORY.zh-CN.md) · [71 个实测结果](results/budgets.csv) · [结果表说明](results/README.zh-CN.md)

<a name="快速开始"></a>

## 🚀 快速开始

下载前先用 `nmoe plan` 选档。推理建议使用 Python 3.11 及以上版本（离线选档和本地导出也兼容 Python 3.10）。这里为权重预留 **24 GiB**，KV 缓存和其他运行开销另算。

```bash
git clone https://github.com/Transl9/Nested-MoE.git
cd Nested-MoE
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
nmoe plan --model Qwen3.5-35B-A3B --max-gib 24
```

`nmoe plan` 默认从已评测的档位中选择符合预算的最大一档。本例选中的是每层 **64 个专家**，权重占 **20.36 GiB**。

也可以运行 [CPU 小模型示例](docs/VALIDATION.zh-CN.md#cpu-自检)，无需下载权重就能试跑训练和导出。

导出 64 专家版，用示例图表试跑一次。如需指定 CUDA 或 CPU 版本，请先安装与本机匹配的 [PyTorch](https://pytorch.org/get-started/locally/)，再安装部署依赖（`'.[deploy]'` 等价于 `'.[hub,infer,vision]'`）。首次导出会逐个读取完整模型的所有分片，共需下载 65.41 GiB。

```bash
python -m pip install '.[deploy]'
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

## 引用

```bibtex
@misc{tu_nested_moe,
  title = {{Nested-MoE}: Learning a Model Family Across Memory Budgets from One Pretrained {MoE}},
  author = {Tu, Chongjun and Cheng, Wei and Ye, Peng and Rong, Yicheng and Yu, Gang and Zou, Difan and Chen, Tao},
  year = {2026},
  eprint = {2612.37744},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {https://arxiv.org/abs/2612.37744}
}
```
