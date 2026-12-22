<h1 align="center">Nested-MoE</h1>
<p align="center"><strong>Learning a Model Family Across Memory Budgets from One Pretrained MoE</strong></p>
<p align="center">
  <a href="#checkpoints">Checkpoints</a> · <a href="#quick-start">Quick start</a> · <a href="docs/TRAINING.md">Training</a> · <a href="docs/INFERENCE.md">Deployment</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

**Nested-MoE** adapts one pretrained mixture of experts to different memory budgets. After a single training run, you can export smaller models by choosing how many experts to keep per layer. The number of active experts per token stays fixed.

![One Qwen3.5 checkpoint serves several device budgets. The plot compares nine-benchmark mean score against resident BF16 weights.](assets/overview.png)

On **Qwen3.5-35B-A3B**, keeping 128 of 256 experts per layer reduces BF16 weights from **65.39 to 35.37 GiB** and retains **97.1%** of the frozen teacher’s mean score across nine benchmarks.

<a name="news"></a>

## 📰 News

🔥 Nested-MoE now supports **[Qwen4-35B-A3B](results/qwen4/)** alongside the seven backbones in the paper.

<a name="method"></a>

## 🧩 Method

We rank the experts in each layer of the frozen model. Smaller models keep a shorter prefix of that order. We then jointly distill two sampled sizes per step for 125 steps. [How it works](docs/METHODS.md)

![Expert ordering on the left and joint distillation of two nested models on the right.](assets/method.png)

**Before distillation**, Nested-MoE ranks first among nine ordering methods on five of seven backbones, averaged over eight budgets.

![Training-free expert ordering compared with eight pruning baselines on seven backbones. The heatmap shows the rank at each reduced budget.](assets/ordering.png)

<a name="checkpoints"></a>

## 🤗 Checkpoints

Each model name links to its Hugging Face repository. Use [`nmoe plan`](#quick-start) to choose a size that fits your memory budget before downloading the weights.

| Model | Experts | Weights (GiB) | Score ratio |
|---|---:|---:|---:|
| [Qwen3-VL-30B-A3B-Thinking](https://huggingface.co/Transl/Nested-MoE-Qwen3-VL-30B-A3B-Thinking) | 8–128 | 57.87 → 30.86 | 93.0% |
| [Qwen3.5-35B-A3B](https://huggingface.co/Transl/Nested-MoE-Qwen3.5-35B-A3B) | 16–256 | 65.39 → 35.37 | 97.1% |
| [Qwen3.6-35B-A3B](https://huggingface.co/Transl/Nested-MoE-Qwen3.6-35B-A3B) | 16–256 | 65.39 → 35.37 | 97.9% |
| [Qwen3.5-122B-A10B](https://huggingface.co/Transl/Nested-MoE-Qwen3.5-122B-A10B) | 16–256 | 228.29 → 120.26 | 96.3% |
| [Qwen3.8-Flash-Next](https://huggingface.co/Transl/Nested-MoE-Qwen3.8-Flash-Next) | 32–512 | 330.42 → 217.86 | 97.9% |
| [GLM-5.3-Flash](https://huggingface.co/Transl/Nested-MoE-GLM-5.3-Flash) | 18–288 | 584.74 → 301.19 | 94.4% |
| [DeepSeek-V4.1-Flash](https://huggingface.co/Transl/Nested-MoE-DeepSeek-V4.1-Flash) | 24–384 | 475.24 → 340.69 | 98.4% |
| [Qwen4-35B-A3B](https://huggingface.co/Transl/Nested-MoE-Qwen4-35B-A3B) | 16–256 | 104.24 → 74.22 | 97.3% |

Choose any number of experts per layer within the listed range. Arrows show how weight size changes when you halve the expert count **after distillation**. The last column gives the resulting nine-benchmark mean as a percentage of the frozen teacher’s mean.

[Recommended export budgets](docs/INFERENCE.md#recommended-export-budgets) · [GPU memory](docs/MEMORY.md) · [Full results](results/budgets.csv)

<a name="quick-start"></a>

## 🚀 Quick start

Use Python 3.11 to choose a size without downloading weights. This example reserves **24 GiB** for weights, with extra space for the KV cache and runtime.

```bash
git clone https://github.com/Transl9/Nested-MoE.git
cd Nested-MoE
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install .
nmoe plan --model Qwen3.5-35B-A3B --max-gib 24
```

The largest tested model that fits has **64 experts per layer** and **20.36 GiB** of weights.

Run `python results/qwen4/reproduce.py` to check the [seven intermediate Qwen4 sizes](results/qwen4/). To try training and export without a checkpoint, run the [small CPU example](docs/VALIDATION.md#cpu-check).

Export the 64-expert model and try it on the sample chart. The first export downloads all 65.41 GiB, one shard at a time.

```bash
python -m pip install '.[hub,infer,vision]'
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
