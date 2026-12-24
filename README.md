<p align="center">
  <a href="https://transl9.github.io/Nested-MoE/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/nested-moe-dark.svg">
      <img src="assets/nested-moe.svg" width="405" alt="Nested-MoE" title="Learning a Model Family Across Memory Budgets from One Pretrained MoE">
    </picture>
  </a>
</p>
<p align="center">
  <strong><a href="https://arxiv.org/abs/2612.37744">arXiv:2612.37744</a> · <a href="https://transl9.github.io/Nested-MoE/">Project page</a> · <a href="https://huggingface.co/collections/Transl/nested-moe">Models</a> · <a href="#citation">Cite</a></strong>
</p>
<p align="center">
  <a href="#checkpoints">Checkpoints</a> · <a href="#quick-start">Quick start</a> · <a href="#method">Method</a> · <a href="#results">Results</a> · <a href="docs/TRAINING.md">Training</a> · <a href="docs/INFERENCE.md">Deployment</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

**Nested-MoE** adapts one pretrained mixture-of-experts model to many memory budgets in a single training run. At export time, choose how many experts to keep per layer. Each token still activates the same number of experts.

![One Qwen3.5 checkpoint yields models for different devices. The plot shows nine-benchmark mean score against BF16 weight size.](assets/overview.png)

On **Qwen3.5-35B-A3B**, keeping 128 of 256 experts per layer cuts BF16 weights from **65.39 to 35.37 GiB** while retaining **97.1%** of the original model’s mean score across nine benchmarks.

<a name="news"></a>

**News** · 🔥🔥🔥 We tested [Qwen4-35B-A3B](results/qwen4/) at 15 sizes, including seven never sampled during training.

<a name="method"></a>

## 🧩 Method

We rank the experts in each layer of the frozen model. The 64-expert model uses the first 64 in each ranking, all of which also belong to the 128-expert model. At each of 125 distillation steps, we sample two sizes and update their shared weights. [Method details](docs/METHODS.md)

![Stage one ranks experts in each layer. Stage two jointly distills two sizes that share a prefix of that ranking.](assets/method.png)

<a name="results"></a>

## 📊 Results

**Before distillation**, Nested-MoE ranks first among nine expert ordering methods on **five of the seven models** in the paper, based on the mean score across eight export sizes. For Qwen4, we evaluated only Nested-MoE.

<p align="center">
  <a href="assets/ordering.png">
    <picture>
      <source media="(max-width: 640px)" srcset="assets/ordering-mobile.png">
      <img src="assets/ordering.png" alt="Expert ordering before distillation at eight expert counts per layer. Nested-MoE leads on five models. NAEE leads on Qwen3.8 and RAZOR on GLM. Qwen4 shows only Nested-MoE.">
    </picture>
  </a>
</p>

**After distillation**, all eight models score higher when keeping **one quarter of the experts** per layer. For Qwen3.5-35B-A3B at 64 experts, the nine-benchmark mean rises from **44.9 to 60.6**. With **half the experts**, the eight models retain **93.0–98.4%** of their original teachers’ mean scores.

<p align="center">
  <a href="assets/distillation.png">
    <picture>
      <source media="(max-width: 640px)" srcset="assets/distillation-mobile.png">
      <img src="assets/distillation.png" alt="Mean scores before and after distillation at the same eight sizes for each model. With one quarter of the experts, gains range from 1.3 to 17.0 points.">
    </picture>
  </a>
</p>

<a name="checkpoints"></a>

## 🤗 Checkpoints

The full pool is the original number of routed experts per MoE layer. You can keep any whole number within the listed range. [VRAM estimates](results/device-memory.csv) cover all weights loaded on one GPU, excluding the KV cache and runtime overhead. Because GLM casts select layers on load and DeepSeek’s native converter adds layout padding, those two rows differ slightly from the on-disk tensor sizes in [budgets.csv](results/budgets.csv).

| Model on Hugging Face | Full pool | Kept per layer | VRAM for weights (GiB) |
|---|---:|---:|---:|
| [Qwen3-VL-30B-A3B-Thinking](https://huggingface.co/Transl/Nested-MoE-Qwen3-VL-30B-A3B-Thinking) | 128 | 8–128 | 7.23–57.87 |
| [Qwen3.5-35B-A3B](https://huggingface.co/Transl/Nested-MoE-Qwen3.5-35B-A3B) | 256 | 16–256 | 9.11–65.39 |
| [Qwen3.6-35B-A3B](https://huggingface.co/Transl/Nested-MoE-Qwen3.6-35B-A3B) | 256 | 16–256 | 9.11–65.39 |
| [Qwen4-35B-A3B](https://huggingface.co/Transl/Nested-MoE-Qwen4-35B-A3B) | 256 | 16–256 | 47.96–104.24 |
| [Qwen3.5-122B-A10B](https://huggingface.co/Transl/Nested-MoE-Qwen3.5-122B-A10B) | 256 | 16–256 | 25.73–228.29 |
| [Qwen3.8-Flash-Next](https://huggingface.co/Transl/Nested-MoE-Qwen3.8-Flash-Next) | 512 | 32–512 | 119.37–330.42 |
| [GLM-5.3-Flash](https://huggingface.co/Transl/Nested-MoE-GLM-5.3-Flash) | 288 | 18–288 | 53.03–584.77 |
| [DeepSeek-V4.1-Flash](https://huggingface.co/Transl/Nested-MoE-DeepSeek-V4.1-Flash) | 384 | 24–384 | 224.31–476.58 |

> **Running on a smaller GPU?** With `--mmap-ngram`, GPU weight estimates start at **9.81 GiB** for Qwen4-35B-A3B (38.15 GiB host RAM for the n-gram table) and **24.00 GiB** for Qwen3.8-Flash-Next (95.37 GiB host RAM). Allow additional GPU memory for inference. [Find a model size for your GPU →](docs/MEMORY.md)

[Recommended sizes](docs/INFERENCE.md#recommended-export-budgets) · [GPU memory](docs/MEMORY.md) · [All 71 measurements](results/budgets.csv) · [How to read the results](results/README.md)

<a name="quick-start"></a>

## 🚀 Quick start

Use `nmoe plan` to choose a size before downloading weights. Python 3.11+ is recommended for inference (offline planning and local export also work on Python 3.10). This example sets aside **24 GiB for weights**. The KV cache and runtime need additional memory.

```bash
git clone https://github.com/Transl9/Nested-MoE.git
cd Nested-MoE
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
nmoe plan --model Qwen3.5-35B-A3B --max-gib 24
```

The largest tested model that fits has **64 experts per layer** and **20.36 GiB** of weights.

To try training and export without downloading weights, run the [CPU example](docs/VALIDATION.md#cpu-check).

Export the 64-expert model and try it on the sample chart. First install a [PyTorch](https://pytorch.org/get-started/locally/) build matching your hardware if needed, then install the deployment extras (`'.[deploy]'`, equivalent to `'.[hub,infer,vision]'`). The first export downloads all 65.41 GiB, one shard at a time.

```bash
python -m pip install '.[deploy]'
nmoe download --model Qwen3.5-35B-A3B \
  --experts 64 --resume --output exports
nmoe run --source exports/M64 --image examples/chart.png \
  --prompt "Which bar is tallest? Answer with A, B or C only."
```

The expected answer is `B`. To fit a smaller device, export 32 experts directly from the 64-expert model. This requires no further download or training.

```bash
nmoe export --model Qwen3.5-35B-A3B \
  --source exports/M64 --experts 32 --output exports
```

To train from a pretrained backbone on your own data, see [Training](docs/TRAINING.md). For local checkpoints, resumable downloads and DeepSeek, see [Deployment and inference](docs/INFERENCE.md).

<a name="license"></a>

## 📄 License

The code is licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for third-party code. Weights, expert orders and datasets have separate terms. The [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/LICENSE) requires a separate license for certain commercial uses of Qwen3.8-Flash-Next.

## Citation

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
