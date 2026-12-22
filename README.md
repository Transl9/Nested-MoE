<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/nested-moe-dark.svg">
    <img src="assets/nested-moe.svg" width="440" alt="Nested-MoE — Train once. Export to fit." title="Learning a Model Family Across Memory Budgets from One Pretrained MoE">
  </picture>
</p>
<p align="center">
  <a href="#checkpoints">Checkpoints</a> · <a href="#quick-start">Quick start</a> · <a href="#method">Method</a> · <a href="#results">Results</a> · <a href="docs/TRAINING.md">Training</a> · <a href="docs/INFERENCE.md">Deployment</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

**Nested-MoE** adapts one pretrained mixture-of-experts model to many memory budgets in a single training run. At export time, choose how many experts to keep per layer. Each token still activates the same number of experts.

![One Qwen3.5 checkpoint yields models for different devices. The plot shows nine-benchmark mean score against BF16 weight size.](assets/overview.png)

On **Qwen3.5-35B-A3B**, keeping 128 of 256 experts per layer cuts BF16 weights from **65.39 to 35.37 GiB** while retaining **97.1%** of the original model’s mean score across nine benchmarks.

<a name="news"></a>

**New** · We tested [Qwen4-35B-A3B](results/qwen4/) at 15 sizes, including seven never sampled during training.

<a name="method"></a>

## 🧩 Method

We rank the experts in each layer of the frozen model. The 64-expert model uses the first 64 in each ranking, all of which also belong to the 128-expert model. At each of 125 distillation steps, we sample two sizes and update their shared weights. [Method details](docs/METHODS.md)

![Stage one ranks experts in each layer. Stage two jointly distills two sizes that share a prefix of that ranking.](assets/method.png)

<a name="results"></a>

## 📊 Results

**Before distillation**, we compare nine ways to rank experts. Nested-MoE has the highest mean score across eight budgets on five of the seven models in the paper.

![Expert ordering before distillation. Each curve shows the mean score across nine benchmarks, and the heatmap shows Nested-MoE’s rank.](assets/ordering.png)

**After distillation**, all eight models score higher at **one quarter of the experts**. For Qwen3.5-35B-A3B with 64 experts per layer, the nine-benchmark mean rises from **44.9 to 60.6**.

<a href="assets/distillation.png">
  <picture>
    <source media="(max-width: 640px)" srcset="assets/distillation-mobile.png">
    <img src="assets/distillation.png" alt="Before and after distillation on eight models. At one quarter of the experts, gains range from 1.3 to 17.0 points. Diamonds mark seven extra Qwen4 sizes.">
  </picture>
</a>

<a name="checkpoints"></a>

## 🤗 Checkpoints

With **half the experts per layer**, the eight models retain **93.0–98.4%** of their original teachers’ mean scores across nine benchmarks. The arrows compare expert counts and weight sizes for the full and reduced exports after distillation.

| Model on Hugging Face | Kept per layer | Size (GiB) | Score vs. base |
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
<summary>All export ranges and weight sizes</summary>

Choose any integer within the range for your model. The endpoints show the smallest and largest exports. Sizes exclude the KV cache and runtime overhead. Scores are available only for [evaluated sizes](results/budgets.csv).

| Model | Experts per layer | Weights (GiB) |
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

[Recommended sizes](docs/INFERENCE.md#recommended-export-budgets) · [GPU memory](docs/MEMORY.md) · [All 71 measurements](results/budgets.csv)

<a name="quick-start"></a>

## 🚀 Quick start

Use `nmoe plan` to choose a size before downloading weights. This example sets aside **24 GiB for weights**. The KV cache and runtime need additional memory.

```bash
git clone https://github.com/Transl9/Nested-MoE.git
cd Nested-MoE
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install .
nmoe plan --model Qwen3.5-35B-A3B --max-gib 24
```

The largest tested model that fits has **64 experts per layer** and **20.36 GiB** of weights.

To try training and export without downloading weights, run the [CPU example](docs/VALIDATION.md#cpu-check).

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
