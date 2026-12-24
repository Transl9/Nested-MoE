# Deployment and inference

[简体中文](INFERENCE.zh-CN.md) · [Home](../README.md) · [Recommended budgets](#recommended-export-budgets) · [Choose a size](#choose-a-size) · [Download](#download-and-export) · [Run](#run-a-prompt) · [Python](#load-an-export-in-python) · [DeepSeek](#deepseek-v41-flash) · [Troubleshooting](#troubleshooting)

## Install

Use Python 3.11 or newer for inference. The Transformers version required by these models does not install on Python 3.10. The downloader, planner and local exporter also work on Python 3.10. The last two have no third-party dependencies. Use a fresh virtual environment, a 64-bit OS and a filesystem that supports large files. These commands assume a POSIX shell in the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[hub]'
nmoe list
```

To run a prompt, install a compatible [PyTorch build](https://pytorch.org/get-started/locally/) for the host first, then install the inference dependencies (or `python -m pip install '.[deploy]'` to install `hub`, `infer` and `vision` together).

```bash
python -m pip install '.[infer,vision]'
python -m pip check
```

The reference checks used Linux, Python 3.11, torch 2.16.0 CPU, torchvision 0.29.2 CPU, Transformers 5.27.1, Accelerate 1.16.0, huggingface_hub 2.8.0 and safetensors 0.8.0. [Tested package versions](../requirements/cpu-tested.txt) are constraints for that environment. GPU hosts need a mutually compatible torch and torchvision build. DeepSeek's native GPU path uses a separate upstream environment.

## Recommended export budgets

**For your first export, start with one of the eight sizes listed for your model.** Pass the number to `--experts` to set the pool of experts in each routed layer. The number active per token stays fixed. Every listed size was sampled during training and [evaluated on nine benchmarks](../results/budgets.csv). The first seven rows cover the paper’s models. Qwen4 is a follow-up experiment.

| Model | Recommended experts per layer |
|---|---|
| Qwen3-VL-30B-A3B-Thinking | 8, 16, 24, 32, 48, 64, 96, 128 |
| Qwen3.5-35B-A3B | 16, 32, 48, 64, 96, 128, 192, 256 |
| Qwen3.6-35B-A3B | 16, 32, 48, 64, 96, 128, 192, 256 |
| Qwen3.5-122B-A10B | 16, 32, 48, 64, 96, 128, 192, 256 |
| Qwen3.8-Flash-Next | 32, 64, 96, 128, 192, 256, 384, 512 |
| GLM-5.3-Flash | 18, 36, 54, 72, 108, 144, 216, 288 |
| DeepSeek-V4.1-Flash | 24, 48, 72, 96, 144, 192, 288, 384 |
| Qwen4-35B-A3B | 16, 32, 48, 64, 96, 128, 192, 256 |

At 128 experts per layer, Qwen3.5-35B-A3B saves **45.9%** of the full export’s weight storage and retains **97.1%** of the pretrained model’s nine-benchmark mean (70.97 vs. 73.11). A `score_retained_pct` above 100% means the export scored higher than the pretrained model. [Column definitions and exact values](../results/README.md)

### Seven intermediate sizes on Qwen4

Over 125 updates, training sampled two sizes per step. None of those 250 draws selected **24, 40, 56, 80, 112, 160 or 224** experts per layer. We exported all seven sizes from the same checkpoint using the original expert order, with no further calibration or training.

![The 15 measured Qwen4 sizes. Blue circles mark the eight sizes sampled during training and orange diamonds mark seven additional evaluations.](../assets/qwen4-budgets.png)

**At all seven intermediate sizes, the nine-benchmark mean fell between the means at the two neighboring training sizes.** For example, 64, 80 and 96 experts scored 63.04, **66.20** and 69.68. Every point is measured. Compared with the smaller neighbor, 54 of 63 individual benchmark scores improved, two tied and seven declined. [Results and reproduction](../results/qwen4/)

## Choose a size

With `--max-gib`, `nmoe plan` picks the largest **evaluated** size that fits. For Qwen4, it considers all 15 measured sizes. Use `--experts` to specify another supported integer count or `--any-count` to search all counts. The planner reports weight size and a dash for the score at unevaluated counts.

The table rounds weight sizes to two decimals. By default, `--max-gib` checks exact tensor bytes. For example, Qwen3.5-35B-A3B at 128 experts needs 35.37269 GiB, so `--max-gib 35.37` selects 96 experts. To select the 128-expert version directly, use `--experts 128`.

Use the full model name from `nmoe list`, such as `Qwen3.5-35B-A3B`, or the matching Hub ID, `Transl/Nested-MoE-Qwen3.5-35B-A3B`. Both select the same checkpoint in `nmoe` and `nmoe-train`.

For per-card weight estimates on all eight backbones, see [GPU memory and placement](MEMORY.md). The estimates below cover the complete checkpoint unless a specific measurement is identified.

```bash
nmoe plan --model Qwen4-35B-A3B
nmoe plan --model Qwen4-35B-A3B --experts 40 77 80 112 --json
nmoe plan --model Qwen3.5-35B-A3B --max-gib 24
nmoe plan --model Qwen3.5-35B-A3B --max-gib 24 --any-count
nmoe plan --model Qwen4-35B-A3B --max-gib 13 --per-gpu
```

| What you know | What to use |
|---|---|
| Count you want to keep in each routed layer | `--experts`. The count is the available pool. Each token still activates the original top-k. |
| Total space for weight tensors | `--max-gib` selects the largest evaluated count within that space. `--any-count` also considers counts with no score. |
| Model load per GPU under the Qwen4 evaluation setup | `--per-gpu` selects among measured Qwen4 loads only. Reserve headroom before setting the limit. |
| Exact file payload or transfer volume | `--json` returns tensor bytes, download bytes and the largest input shard separately. |

At any supported expert count, total tensor bytes equal the fixed tensor bytes plus a constant times that count. The constant sums the cost of one more expert and its associated routing entries across **all** routed layers. It includes any corresponding scales and biases. The storage calculation uses the actual checkpoint layouts. It does not predict quality, peak memory, throughput or latency.

A Qwen4 export with 80 experts contains 62.97 GiB of tensors. In the evaluation setup, two-way tensor parallelism and CPU placement of the n-gram table gave a measured **12.94 GiB of model load per GPU**. That number excludes host memory, KV cache, activations, graphs and other runtime overhead. The `auto` setting below lets Transformers choose a device map. It does not configure tensor parallelism. A device with 13 GiB free is not guaranteed to run the model. [Loading observations and KV cache allocations](../results/qwen4/memory.csv) are recorded separately for all 15 sizes.

## Download and export

Use `nmoe download` to fetch a checkpoint from Hugging Face. If you already have the full Nested-MoE checkpoint locally, use `nmoe export` directly.

**Check access first.** `nmoe download --model Qwen4-35B-A3B --experts 80 --dry-run` contacts the Hub for metadata alone. It checks that all required file names and sizes match the installed release, and compares LFS digests where available. A dry run cannot prove that a CDN can serve every byte. The actual download verifies every file against its pinned SHA-256.

**One destination.** This mode fetches the full input one source shard at a time. It saves local storage. Bandwidth is still the full download reported by `plan`.

```bash
nmoe download --model Qwen4-35B-A3B --experts 80 --resume --output exports
nmoe verify exports/M80
```

**Multiple destinations.** The full downloaded checkpoint becomes the reusable source. Each output is independent. Allow enough free disk for the input, all requested outputs and temporary files.

```bash
nmoe download --model Qwen4-35B-A3B --output full/Qwen4-35B-A3B
nmoe verify full/Qwen4-35B-A3B --model Qwen4-35B-A3B
nmoe export --model Qwen4-35B-A3B --source full/Qwen4-35B-A3B --experts 16 40 77 112 --dry-run
nmoe export --model Qwen4-35B-A3B --source full/Qwen4-35B-A3B --experts 16 40 77 112 --output family
nmoe verify family/M77
```

Use the full recovered checkpoint from the [matching model](../README.md#checkpoints). You can also use the `recovered/` folder from the [trainer](TRAINING.md) as a local source. It carries its own order. The original base model has different weights. Even models with identical dimensions have different expert orders. The downloader resolves the Hub revision once and only fetches files pinned in the installed package. The JSON it prints includes the resolved commit. Pass `--revision` with that commit to repeat a download.

- `nmoe verify FOLDER --model ID` checks a full source against the installed release manifest. This also works with an existing complete Hub snapshot. Extra files such as the Hub cache are ignored.
- `nmoe export --dry-run` reads the index and headers without copying tensors. Local export assumes a trusted source. Use the source verification command first if the download came from another tool.
- `nmoe verify FOLDER` checks an exported model, including its order, indices, shapes, inventory and file hashes. `--fast` skips hashing large weight payloads. The local export manifest records provenance and detects accidental corruption. It cannot authenticate an arbitrary third-party checkpoint.
- The CLI refuses to overwrite existing outputs. A failed full download can reuse completed files when you repeat the same command. With `--experts`, add `--resume` **on the first run** to checkpoint progress. After an interruption, repeat the same command. A hidden sibling folder holds each completed output shard and a receipt bound to the Hub commit, expert count, order and input file. The downloader rechecks the headers and SHA-256 before reuse. Only unfinished input shards and small metadata files need to be fetched again. Without this flag, a failed stream starts over.
- Keep the partial directory on a trusted filesystem. A changed Hub commit starts a separate download. To resume a specific release, use the same `--revision`. If the CLI reports a corrupt receipt or shard, use a fresh destination.

Each `M<count>` folder contains a config, a safetensors index and physical shards, tokenizer assets, applicable notices and `export_manifest.json`. For each routed layer the exporter selects the leading native IDs in that layer's order, sorts the selected IDs for storage, compacts the tensors and copies the matching router rows. IDs can move between compact layouts. Compare `original_expert_ids` in the manifest to trace membership. Shared experts, attention and vision tensors are unchanged.

### Shrink an existing export

Use a larger `M<count>` folder as the source. Keep its original `export_manifest.json` and all files next to it. An existing export can produce any **strictly smaller** supported count of the same model. Its on-disk expert slots are compacted. Simply taking the first 40 slots of an 80-expert file would generally keep the wrong experts. The exporter maps the required native IDs into the parent slots independently for each layer.

```bash
nmoe export --model Qwen4-35B-A3B --source exports/M80 --experts 77 40 --dry-run
nmoe export --model Qwen4-35B-A3B --source exports/M80 --experts 77 40 --output smaller
nmoe verify smaller/M40
```

The actual conversion first checks the parent hashes. The dry run skips weight hashing. Existing outputs are left in place, so use a fresh destination and allow disk space for both sizes. Inference uses the same commands as a direct export. An already deployed DeepSeek model needs its original portable checkpoint, before any conversion to rank-specific files, for this operation.

For a local full checkpoint, [check_nested.py](../examples/check_nested.py) can verify shrink plans without making new weight files. For example, `python examples/check_nested.py --model Qwen4-35B-A3B --source full/Qwen4-35B-A3B --experts 80 77 40 16` maps each planned byte interval back to the original shard and compares it with the direct plan. See [validation](VALIDATION.md#check-every-adjacent-pair-offline) for the full scan.

## Run a prompt

After installation and export, generation only needs local files. CPU is suitable for a correctness check on a sufficiently large machine. It can be slow.

```bash
nmoe run --source exports/M80 --device cpu --max-new-tokens 32 \
  --prompt "What is two plus three? Answer with just the number."
nmoe run --source exports/M80 --image examples/chart.png \
  --prompt "Which bar is tallest? Answer with A, B or C only."
```

![Three blue bars. B is tallest.](../examples/chart.png)

Expected replies on this Qwen4 example are `5` and `B`. These two prompts only check that text and image inputs work. See [the full benchmark results](../results/budgets.csv) for quality comparisons.

The runner uses a model's own chat template, greedy decoding and BF16 for the Transformers paths. Pick `--device auto` (default), `cpu` or a specific device such as `cuda:0`. An explicit GPU must have room for the assigned weights and runtime. Selecting `cpu` requires host memory. Inference never downloads a second model.

| Family | Details |
|---|---|
| `Qwen3.5-35B-A3B`, `Qwen3.6-35B-A3B`, `Qwen3.5-122B-A10B` | Native Qwen3.5 MoE classes. `--reasoning` requests thinking where the template supports it. |
| `Qwen3-VL-30B-A3B-Thinking`, `GLM-5.3-Flash` | The chat templates start in thinking mode. Allow enough tokens to reach the final answer, e.g. `--max-new-tokens 512`. GLM uses low effort by default and high effort with `--reasoning`. |
| `Qwen3.8-Flash-Next` | Uses the Qwen4Exp class and a large n-gram table. Leave sufficient host memory for automatic placement. Review [the Qwen commercial terms](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/LICENSE). |
| `Qwen4-35B-A3B` | The supplied tokenizer and processor contain Python code. The runner checks the local code and tokenizer/processor configurations against the installed checksums before enabling the custom loader. |
| `DeepSeek-V4.1-Flash` | Use the separate path below. Routed FP4 experts and their native scales are preserved. |

## Load an export in Python

Each exported `M<count>` folder is a standard Hugging Face Transformers checkpoint with only the routed expert count updated in `config.json` and compacted safetensors shards. For the seven Transformers backbones, load it directly from disk:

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

Architecture notes when integrating directly:

- **Qwen4-35B-A3B**: Run `nmoe verify` (or use `nmoe.inference.inputs`, which checks pinned checksums) before passing `trust_remote_code=True` to `AutoProcessor` / `AutoTokenizer`.
- **Qwen4 and Qwen3.8 with CPU n-gram mapping**: Load with `from nmoe.mapped import load_mapped, place_mapped` instead of `from_pretrained` to keep the n-gram table mapped on host memory.
- **DeepSeek-V4.1-Flash**: Use the pinned upstream converter and runtime described in [DeepSeek-V4.1-Flash](#deepseek-v41-flash).
- **Serving engines (vLLM, SGLang, etc.)**: Because the exported folders keep standard safetensors layouts and updated `config.json` expert counts, they are structured for engines that support the corresponding upstream backbone. Verified serving-engine commands and version matrices will be added separately as each stack is tested.

To call the offline planner, memory estimator or exporter from Python without the CLI:

```python
from nmoe.catalog import plan
from nmoe.export import export, verify
from nmoe.memory import placement

rows = plan("Qwen3.5-35B-A3B", max_gib=24)
gpu_layout = placement("Qwen4-35B-A3B", 56, gpus=1, mmap_ngram=True)
```

## Mapped CPU inference

For a short CPU run with **Qwen4** or **Qwen3.8-Flash-Next**, add `--device cpu --mmap-ngram`. The runner keeps the BF16 tensors mapped from disk. It selects rows from the 128 pieces of the n-gram embedding as needed, avoiding a large concatenation at startup. The model, tokenizer, expert count and file layout stay the same. The operating system can evict clean file-backed pages and read them again later. This can be slow on a network drive.

Start from the checkout with `.[hub,infer,vision]` installed. Use a fresh destination or skip the download if you already have the verified export. For Qwen4 with 16 experts, the one-pass export reads 104.25 GiB across all inputs. Allow space for **47.96 GiB** of output tensors, one temporary input shard of up to 4.56 GiB, metadata and cache.

```bash
nmoe download --model Qwen4-35B-A3B --experts 16 --resume --output exports
nmoe verify exports/M16
nmoe run --source exports/M16 --device cpu --mmap-ngram --max-new-tokens 256 \
  --prompt "What is two plus three? Answer with just the number."
nmoe run --source exports/M16 --device cpu --mmap-ngram --max-new-tokens 256 \
  --image examples/chart.png --prompt "Which bar is tallest? Answer with A, B or C only."
```

The expected answers are `5` and `B`. Use a local drive and leave the files in place, unchanged, until the process exits. With this flag, `--device auto` also uses the CPU. For CUDA compute with CPU table lookups, use `--mmap-ngram --gpus 1` or select multiple GPUs as described in the [memory guide](MEMORY.md). This option applies to Qwen4 and Qwen3.8. The ordinary loader remains the default.

### What we measured

Below, each memory entry is **median peak RSS (minimum–maximum), in GiB**, from three fresh Linux processes per cell. Each process loaded a verified Qwen4 export and generated one greedy reply, either to the arithmetic prompt or to the chart above. The second column gives the size of the stored tensors. The other columns include the Python process, library state, live tensors and resident mapped pages through the end of generation.

| Experts | Stored | Arithmetic, standard | Arithmetic, mapped | Chart, standard | Chart, mapped |
|---:|---:|---:|---:|---:|---:|
| 16 | 47.96 | 57.89 (45.90–70.94) | 8.63 (8.61–8.64) | 74.99 (58.49–76.80) | 10.45 (10.43–10.46) |
| 40 | 53.58 | 53.79 (53.25–73.16) | 12.23 (11.81–12.27) | 71.15 (65.82–72.21) | 15.43 (15.24–15.44) |
| 77 | 62.26 | 71.51 (53.46–76.86) | 15.66 (15.30–15.68) | 70.03 (60.04–74.17) | 13.19 (9.24–21.05) |
| 80 | 62.97 | 61.30 (53.91–68.04) | 15.80 (14.90–15.81) | 73.15 (64.40–76.89) | 18.27 (15.95–21.09) |
| 112 | 70.47 | 66.05 (64.08–76.86) | 11.82 (10.46–15.44) | 76.89 (65.58–76.89) | 15.64 (15.04–15.91) |

Peak resident memory depends on the pages touched, system pressure, prompt, image, context length and loader. It can vary substantially even on one machine. These figures do not predict minimum device RAM, GPU usage, throughput or the memory needed for longer requests. Retaining fewer experts can reduce quality. At 16 experts the [nine-task mean](../results/qwen4/) is 43.08, compared with 78.01 at 256.

The 60 measurements use the [reference CPU packages](../requirements/cpu-tested.txt). Each command below starts a new process. Run each three times per export to repeat the measurement. The standard path can need much more RAM, so use just the two mapped commands on a smaller host.

```bash
export OMP_NUM_THREADS=10 MKL_NUM_THREADS=10 OPENBLAS_NUM_THREADS=1
python examples/measure_cpu.py exports/M16 --mmap-ngram
python examples/measure_cpu.py exports/M16 --mmap-ngram --chart
python examples/measure_cpu.py exports/M16
python examples/measure_cpu.py exports/M16 --chart
```

### Does mapping change the output?

[The comparison script](../examples/compare_mapped.py) runs both loaders sequentially. It checks every vocabulary logit, greedy next-token ID and routed expert ID at every input position, with the KV cache disabled. Separately, the CLI generates a reply with each loader. For Qwen4 at 16, 40, 77, 80 and 112 experts, and Qwen3.8 at 128 experts, both loaders gave the same two answers. Across 1,718 positions all 592,640 routed IDs matched. The maximum absolute difference across 426,613,760 logits was zero. These checks cover two inputs on the tested CPU stack. This comparison needs enough RAM for the standard loader.

```bash
python examples/compare_mapped.py exports/M16
```

## DeepSeek-V4.1-Flash

**Large downloads.** Install `.[hub]` and keep Xet enabled on the official Hub. Two uncut embedding shards are about 101.38 GB each (94.42 GiB). For an HTTP-only mirror, the client requests 256 MiB intervals and requires matching `206 Partial Content` and `Content-Range` responses. On a retry, a full download or a stream with `--resume` reuses whole intervals and downloads the interrupted interval again. It verifies the full SHA-256 before consuming either shard. If the mirror ignores the requested range, use the official Hub with Xet. Keep the partial folder on the same filesystem as the export.

The portable check uses the [upstream DeepSeek reference](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6/inference) and PyTorch CPU operations. It memory-maps weights and unpacks active blocks as needed. Fast local storage is helpful. The 192-expert export is 340.69 GiB before file overhead, and the largest input shard alone is about 94.42 GiB. The reference prioritizes a short correctness check. It does not reproduce the exact GPU accumulation order.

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

This CLI loads only the four pinned Python files and the pinned configuration it needs. It checks each file before use and supports a single prompt of up to 4,096 total input and generated tokens. Run it in one process. The tokenizer may warn that Transformers does not recognize the native model type. The reference loader handles the weight tensors itself.

### Native GPU runtime

This is a configuration example for the upstream runtime. The CPU checks above do not validate a particular GPU topology. Review the upstream code and use a separate compatible CUDA environment. Download the files needed for conversion and generation. The generated configuration changes only the main expert count.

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

Conversion needs substantial host memory and additional space for the parallel files. The native converter partitions the backbone and DSpark experts separately. With 192 backbone experts, 128 DSpark experts and eight output groups, a six-way split is invalid. Choose a layout that can divide all relevant dimensions.

### Reproduce the weight layout calculation

Assume each GPU has 96 GiB available **for weights**. We evaluated the pinned converter on the actual safetensors shapes for one, two, four and eight ranks. Each measurement below is the largest tensor payload on any one rank. The converter partitions weights, pads lookups, replicates some tensors and converts the output projection to BF16. Dividing the source size by the GPU count would miss these effects.

| Routed experts | Native source | TP = 4 | TP = 8 | Smallest tested split within 96 GiB |
|---:|---:|---:|---:|---:|
| 384 | 475.24 GiB | 121.70 GiB | 62.55 GiB | 8 |
| 192 | 340.69 GiB | 88.00 GiB | 45.67 GiB | 4 |

The calculation uses **meta tensors**. It does not allocate or measure a running GPU model. Extra GPU memory may be needed for buffers, activations, KV cache, other runtime allocations and requests. See [the exact byte counts](../results/deepseek-placements.json).

With the full DeepSeek-V4.1-Flash checkpoint and the reference directory above, reproduce the calculation without storing a second checkpoint.

~~~bash
python examples/deepseek_layout.py --source full/DeepSeek-V4.1-Flash --reference-dir deepseek-ref/inference \
  --experts 384 192 --model-parallel 8 4 2 1
~~~

## Troubleshooting

| Symptom | Next step |
|---|---|
| No access or revision mismatch | Check that the chosen repository and revision are available. Match the code release to the weights. Use the [official Hub client](https://huggingface.co/docs/huggingface_hub/en/guides/download) for authenticated access if needed. |
| Wrong order, architecture or checksum | Check the model ID and the source folder. Keep downloads from different revisions separate. Recover a damaged file from the pinned revision and verify again. |
| Disk fills during download | Inspect `nmoe plan --model ID --json`. Allow the output plus the largest temporary shard, metadata and cache. Full and streaming downloads have different retry behavior. |
| Out of device memory | Shorten the input, limit output tokens or pick a smaller count. Account for fixed tensors, input resolution, parallelism and KV cache. |
| Incomplete response | Increase `--max-new-tokens`. The runner rejects thinking-only prefixes. `--reasoning` may require a much larger budget. |
| Optional fast kernel unavailable | The CPU path can fall back to slower PyTorch operations. A kernel fallback warning alone is not a missing tensor. |
| Transformers prints a model-type warning for `deepseek_v41` | We reproduced this warning with Transformers 5.27.1 while loading the tokenizer alone. The CPU runner uses the pinned DeepSeek Transformer for the model. Check the export and the command exit status. A missing tensor, checksum error or failed generation still needs investigation. |
| Custom code rejected | Restore the pinned tokenizer or reference files. Avoid enabling unverified local code to bypass a failed check. |
