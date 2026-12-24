# How many experts fit on each GPU?

[简体中文](MEMORY.zh-CN.md) · [Home](../README.md)

Use `nmoe memory` to choose a physical export. Its input is the memory **per GPU**. It subtracts your runtime allowance and returns the largest eligible prefix by exact byte count. One GiB is 2³⁰ bytes. This command works offline and allocates no model tensors.

```bash
nmoe memory --model Qwen4-35B-A3B --gpus 1 --gib 24 --reserve-gib 4 --mmap-ngram
nmoe memory --model Qwen4-35B-A3B --gpus 1 --gib 24 --reserve-gib 4 --mmap-ngram --any-count
nmoe memory --model Qwen3.5-35B-A3B --gpus 2 --experts 64 77 128
nmoe memory --model DeepSeek-V4.1-Flash --gpus 4 --experts 96 144 192 384
```

With a 24 GiB GPU, a 4 GiB allowance and Qwen4's n-gram table in host memory, the first command selects **56 experts** with **19.19 GiB** of GPU weights. The second selects **59 experts** with **19.89 GiB**. The first choice has a nine-task evaluation. The score for 59 is unknown. Changing the expert count requires an export, with no calibration or further training.

## Reference configurations

Each entry shows **GPU count × capacity in GiB → experts per layer (estimated GiB of weights on the busiest GPU)**. We reserve 4 GiB per device through 32 GiB, then 8 GiB per device. These allowances illustrate how to use the planner. Adjust them after profiling your own prompt length, batch size, image resolution and runtime. The table uses benchmarked expert counts only.

| Backbone | Smaller budget | Medium budget | Larger budget |
|---|---|---|---|
| Qwen3-VL-30B-A3B-Thinking | 1×12 → 8 (7.23) | 1×24 → 32 (17.36) | 1×48 → 64 (30.86) |
| Qwen3.5-35B-A3B | 1×16 → 16 (9.11) | 1×24 → 48 (16.61) | 1×48 → 128 (35.37) |
| Qwen3.6-35B-A3B | 1×16 → 16 (9.11) | 1×24 → 48 (16.61) | 1×48 → 128 (35.37) |
| Qwen3.5-122B-A10B | 1×32 → 16 (25.73) | 2×48 → 64 (33.67) | 4×80 → 256 (59.83) |
| Qwen3.8-Flash-Next | 1×32 → 32 (24.00) | 1×48 → 64 (38.07) | 2×48 → 128 (33.44) |
| GLM-5.3-Flash | 1×80 → 18 (53.03) | 2×80 → 54 (62.27) | 4×80 → 108 (58.99) |
| DeepSeek-V4.1-Flash | 4×80 → 96 (71.16) | 4×96 → 144 (79.58) | 8×80 → 384 (62.55) |
| Qwen4-35B-A3B | 1×16 → 24 (11.68) | 1×24 → 56 (19.19) | 1×48 → 128 (36.07) |

**Host memory matters.** The Qwen4 and Qwen3.8 rows require `--mmap-ngram` and fast local storage. The CPU maps **38.15 GiB** for Qwen4 or **95.37 GiB** for Qwen3.8. The table stays in every export. Allow additional host RAM for the processor, mapped pages, loading and transfers. Lookup speed depends on locality, storage and host-to-device bandwidth. Omit the flag to plan with the tables on the GPU.

With the tested Transformers version, **GLM** loads the two hyper-connection projections in each block as BF16 and its expert routers as FP32. At 18 experts the file tensors occupy 53.09 GiB and the loaded tensors are estimated at 53.03 GiB. At full width the loaded tensors instead occupy 27 MiB more than the stored tensors. In `nmoe memory --json`, the `dtype_adjustment_bytes` field records this difference for the whole model. This is a calculation from the model's parameter types. The CUDA allocator can require more space.

The [full table](../results/device-memory.csv) contains 376 placements for 71 benchmarked sizes. Regenerate it with `python examples/memory_table.py > results/device-memory.csv`. Use `--json` for per-device bytes and the decoder layer assignment. `nmoe plan --max-gib` instead limits the **whole checkpoint** by default.

## Run the selected layout

```bash
nmoe download --model Qwen4-35B-A3B --experts 56 --resume --output exports
nmoe verify exports/M56
nmoe run --source exports/M56 --gpus 1 --mmap-ngram --profile \
  --image examples/chart.png --prompt "Which bar is tallest? Answer with A, B or C only."
```

These commands require access to the released checkpoint. See [installation and storage](INFERENCE.md). A smaller output still reads every full source shard. For the seven Transformers backbones, `--gpus 1`, `2`, `4` or `8` places whole contiguous decoder layers on the selected visible devices. GPU 0 holds the vision model, token embedding and output layers. This split minimizes the largest assigned tensor payload for that placement rule. For an automatic split, omit `--gpus`. With `--mmap-ngram`, the default without an explicit GPU selection runs on CPU.

`--profile` writes one JSON record per used CUDA device to stderr with allocated bytes after loading and peak allocated and reserved bytes over loading and generation. These are PyTorch allocator counters. CUDA contexts, external kernels and other processes may use additional memory. Account for key/value caches, activations, transfer buffers, dtype conversions, allocator overhead and the longest intended request. Run with a representative workload before choosing hardware. The CLI's CUDA path has not been benchmarked here.

**DeepSeek** uses the [native converter and runtime](INFERENCE.md#native-gpu-runtime). Use `nmoe run --device cpu --reference-dir ...` for the portable check. For GPU estimates, the count must divide evenly across tensor-parallel ranks. At four ranks the 192-expert checkpoint needs about **88.00 GiB** of weights per rank, slightly above the exact 88 GiB limit in the 4×96 example. The planner therefore returns 144. If the allowance for weights alone is 96 GiB per GPU, 192 fits on four ranks while 384 needs eight. These results use the [converter's tensor shapes](../results/deepseek-placements.json). No live four- or eight-GPU serving test is implied.

## Measured Qwen4 model loads

The follow-up experiment used BF16, tensor parallelism of two and CPU n-gram lookup. These values are the reported **per-GPU model load** from that setup. The CLI's layer split above uses a different layout. The values exclude the extra memory needed to process requests.

| Retained experts | 16 | 24 | 32 | 40 | 48 | 56 | 64 | 80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GiB per GPU | 5.43 | 6.37 | 7.31 | 8.25 | 9.19 | 10.16 | 11.06 | 12.94 |

| Retained experts | 96 | 112 | 128 | 160 | 192 | 224 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GiB per GPU | 14.82 | 16.73 | 18.57 | 22.33 | 26.08 | 29.84 | 33.59 |

Run `nmoe plan --model Qwen4-35B-A3B --max-gib 13 --per-gpu` to select from these measurements. For host RAM, see the [CPU peak measurements](INFERENCE.md#what-we-measured). For training, use the separate [training memory discussion](TRAINING.md#training-memory).
