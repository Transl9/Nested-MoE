# What if training never drew that expert count?

[简体中文](README.zh-CN.md) · [Home](../../README.md)

Qwen4-35B-A3B is a follow-up to the [seven-backbone study](../../docs/METHODS.md). The full recovered model and the per-layer order are fixed in this experiment. We vary only how many complete routed experts stay in each layer. Each token still activates eight routed experts. Each mean gives equal weight to the nine benchmarks. Failed generations and empty final answers count as zero.

**At 80 experts**, the checkpoint scores 66.20 on the nine-task mean. The two adjacent sizes sampled during training score 63.04 at 64 and 69.68 at 96. We kept the first 80 experts in each layer without retraining, recalibration or reordering.

| Experts | Draws | Before recovery | Recovered mean | Tensors (GiB) | Load per GPU (GiB) |
|---:|---:|---:|---:|---:|---:|
| 16 | 34 | 4.12 | 43.08 | 47.96 | 5.43 |
| **24** | 0 | — | 49.54 | 49.83 | 6.37 |
| 32 | 33 | 21.59 | 54.02 | 51.71 | 7.31 |
| **40** | 0 | — | 56.24 | 53.58 | 8.25 |
| 48 | 30 | 40.04 | 58.76 | 55.46 | 9.19 |
| **56** | 0 | — | 60.59 | 57.34 | 10.16 |
| 64 | 28 | 54.81 | 63.04 | 59.21 | 11.06 |
| **80** | 0 | — | 66.20 | 62.97 | 12.94 |
| 96 | 33 | 66.94 | 69.68 | 66.72 | 14.82 |
| **112** | 0 | — | 73.34 | 70.47 | 16.73 |
| 128 | 33 | 73.17 | 74.66 | 74.22 | 18.57 |
| **160** | 0 | — | 75.70 | 81.73 | 22.33 |
| 192 | 29 | 77.34 | 77.56 | 89.23 | 26.08 |
| **224** | 0 | — | 77.74 | 96.74 | 29.84 |
| 256 | 30 | 76.73 | 78.01 | 104.24 | 33.59 |

**Draws** count the number of times a size appeared in either student role over 125 updates. The seven bold counts are arithmetic midpoints absent from all 250 draws. The individual experts inside their prefixes can receive updates within other sizes. The before-recovery column is available only at the eight sampled counts. Their equal-weight mean rose from 51.84 to 64.85 after recovery, a gain of 13.01 points. The frozen teacher scores 76.73. The full recovered checkpoint scores 78.01.

**Memory** separates the full tensor payload from model load on each GPU during evaluation. We used BF16, tensor parallel degree two and a CPU-resident n-gram table. The last column excludes the host table, KV cache, activations and CUDA graphs. It cannot be used as a minimum device specification. The [inference runner](../../docs/INFERENCE.md) does not set up this evaluation topology.

## How reliable is the pattern?

All seven midpoint means fell between their neighbors. Across the seven comparisons, the midpoint mean was 65.62 versus 62.97 for the smaller neighbors, a gain of **2.65 points** with a paired bootstrap 95% interval of **2.19 to 3.12**. The mean absolute difference between a midpoint and the average of its endpoints was 0.46 points.

Individual benchmarks can move in the opposite direction. Relative to the smaller neighbor, 54 of the 63 comparisons improved, two tied and seven declined. On MathVision-mini, 224 experts scored 79.61 against 83.55 at 192, a difference of 12 correct answers over 304 questions. These results concern one training run and interpolation within its tested range. They do not guarantee monotonic accuracy or predict scores for arbitrary counts.

## How much GPU memory does inference need?

[Loading records](memory.csv) separate the model and the startup KV cache. Across eight recorded observations per size, the minima and maxima agree at the reported precision. At 16 experts the BF16 model load was **5.43 GiB per GPU**, while the serving setup allocated **62.17 GiB** for the startup KV cache. At 256 experts the two values were 33.59 and 34.01 GiB. The cache allocation depends on the serving configuration. Neither column measures peak usage or a minimum hardware requirement. The n-gram table occupies additional host memory.

## Recompute the intermediate scores

Run these commands from the repository root. The base package is enough. No PyTorch installation, checkpoint or benchmark download is required.

```bash
python -m pip install .
python results/qwen4/reproduce.py
```

The script recomputes all 15 means from the [higher-precision benchmark scores](../../src/nmoe/results.json), checks the [two-decimal table](../budgets.csv) and compares each of the seven midpoints with its neighbors. The confidence interval above comes from 10,000 stratified paired resamples of the original evaluation. Aggregate scores alone cannot reproduce that interval.

[Experiment settings](recipe.json) · [Training draws](draws.csv) · [Weight sizes and expert ID checksums](../layouts.csv)
