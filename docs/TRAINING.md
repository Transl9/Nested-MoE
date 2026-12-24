# Train a Nested-MoE on your own images

[简体中文](TRAINING.zh-CN.md) · [Home](../README.md) · [Deployment](INFERENCE.md) · [Memory](MEMORY.md) · [Method](METHODS.md)

**For inference**, go straight to [download and export](INFERENCE.md#download-and-export). Each checkpoint includes the expert order for every layer, so you can export a smaller model without retraining or recalibration.

To train Nested-MoE, start from pretrained weights and supply your own image–question pairs. The four examples in this repository let you check the workflow.

<a name="first-run-on-cpu"></a>

## Install and test

Use Python 3.11 or 3.12 with compatible builds of PyTorch and torchvision. In a fresh environment, run these commands from the repository root. [Tested CPU versions](../requirements/cpu-tested.txt)

```bash
python -m pip install '.[train,test]'
python -m pytest -q tests/test_training_workflow.py
```

The optional second command checks expert ordering, training and export on CPU with a small Qwen3.5 model. It needs no pretrained weights. [Test coverage and optional checks](VALIDATION.md#cpu-check)

## Prepare your input

Use UTF-8 JSON Lines, one object per line. The [starter](../examples/starter.jsonl) contains four questions about [this chart](../examples/chart.png). For an example stored next to `chart.png`, a line looks like this.

```json
{"question":"<image>\nWhich bar is tallest?\nA. Left\nB. Center\nC. Right","images":["chart.png"],"reference":"B"}
```

- Every `<image>` consumes one image in order. Multiple images are supported. Paths must stay inside the JSONL directory. Remote URLs, absolute paths and escaping symlinks are rejected.
- Write the user question without model control tokens. The native processor builds the conversation and inserts the images. The optional `reference` string never enters the prompt.
- The deterministic verifier supports numerical scalars, simple fractions and an A–D letter bound to explicit choices in the question. It requires a complete, unambiguous final answer after the model's reasoning boundary. A missing or unsupported reference, a timeout or an ambiguous answer leaves that example's larger-branch gradients unmasked. Both branches still receive distillation supervision.
- The default ranking data are the first `--calibration-rows` prepared inputs and their frozen teacher responses, capped at the available count. For a separate calibration set, add `--calibration-data calibration.jsonl` to `prepare` or `all`. Use the same image fields, with `response` in place of `reference`. Give the continuation after the thinking prefix, including one `</think>` and the final answer. The trainer appends EOS. For example, `"The center bar is tallest.</think>\nB"`. Keep evaluation examples separate.
- Keep `--work-dir` private. It holds prompt tensors, references, frozen responses, hidden states, orders and restart files. Use shared storage on multiple nodes. Use your own licensed input data and check local releases for sensitive content.

## Choose the right source

| Pretrained backbone (`--model`) | Routed experts per layer | Per-token top-k |
|---|---:|---:|
| [Qwen3-VL-30B-A3B-Thinking](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Thinking/tree/d0ed0380729be07a546fdefafbb4fe411f341e92) | 128 | 8 |
| [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/tree/2508b2437e382c605eb0fc52b83f5545960f6b4a) | 256 | 8 |
| [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/tree/345d467b117d1fd5eda9b879a5988de9ae5f47a7) | 256 | 8 |
| [Qwen3.5-122B-A10B](https://huggingface.co/Qwen/Qwen3.5-122B-A10B/tree/dc4d348443bc740c68e2d77492492c11606384d5) | 256 | 8 |
| [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/812d96e10a0dd82b69d749e68693698cf6c36daa) | 512 | 10 |
| [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash/tree/46a050bec13002ad29ee795c16e61cf4fa3c4a9c) | 288 | 8 |
| [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6) | 384 | 6 |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920) | 256 | 8 |

The [pretrained file inventory](../src/nmoe/training/bases.json) pins each revision, file size and SHA-256. `--base DIRECTORY` points to that upstream snapshot. The trainer checks all listed files. Qwen4 uses revision `849378c8db0d4537b7c6731738147378729d8920`, before the upstream MTP update. For a fresh upstream download, **replace** `--base DIRECTORY` with `--download-base`. This can transfer hundreds of GB. It is never selected by default.

**For Qwen3.5-35B-A3B and Qwen3.5-122B-A10B**, point `--assets` and `--base` at the same pinned upstream snapshot. The trainer adapts the configuration in the work directory and checks each file against the release manifest. It leaves the base intact.

The other six models require the matching Nested-MoE processor files. Use `--assets` to specify a local directory or omit it to fetch only the required files from the [model repository](../README.md#checkpoints). Use `--asset-revision` to pin a revision. Qwen4's custom code is checked before loading. DeepSeek also needs the [pinned upstream implementation](INFERENCE.md#deepseek-v41-flash). Pass `--reference-dir deepseek-ref/inference` to use a local copy. Set `HF_HUB_OFFLINE=1` when all inputs are local.

### Prepare four questions without weights

If you already have the pinned Qwen3.5-35B snapshot, set `BASE` to its path and skip `hf download`. Otherwise the command below fetches only the tokenizer, templates and other small files (about 22 MiB). Expect four entries in `runs/prepare/inputs/rows.json`. Use a fresh work directory or add `--resume` to repeat the command.

```bash
BASE=models/Qwen3.5-35B-A3B
hf download Qwen/Qwen3.5-35B-A3B config.json generation_config.json \
  tokenizer.json tokenizer_config.json vocab.json merges.txt chat_template.jinja \
  preprocessor_config.json video_preprocessor_config.json LICENSE \
  --revision 2508b2437e382c605eb0fc52b83f5545960f6b4a --local-dir "$BASE"
nmoe-train prepare --model Qwen3.5-35B-A3B --assets "$BASE" \
  --data examples/starter.jsonl --work-dir runs/prepare --device cpu
```

If you downloaded only the small files, keep the current `BASE`, skip the first line below and replace `--base "$BASE"` with `--download-base`. This downloads the pinned model weights.

## A full-size integration check

Run one CPU update on the complete **Qwen3.5-35B** model and export 77 experts per layer. Set `BASE` to a full pinned snapshot, including all weight shards and processor files. Our run peaked at about 132 GiB of host RAM. Allow at least 90 GiB of additional disk space for training and export.

```bash
BASE=/models/Qwen3.5-35B-A3B
ASSETS="$BASE"
WORK=runs/chart
nmoe-train all --model Qwen3.5-35B-A3B --base "$BASE" --assets "$ASSETS" \
  --data examples/starter.jsonl --work-dir "$WORK" --device cpu \
  --limit 1 --batch-size 1 --steps 1 --fixed-lr 0.000016 --cpu-one-step \
  --teacher-tokens 2048 --probe-tokens 1024 --context 4096 --chunk 64 \
  --calibration-rows 1 --stride 1
nmoe verify "$WORK/recovered"
nmoe export --model Qwen3.5-35B-A3B --source "$WORK/recovered" --experts 77 --output "$WORK/exports"
nmoe verify "$WORK/exports/M77"
nmoe run --source "$WORK/exports/M77" --device cpu --image examples/chart.png \
  --prompt "Which bar is tallest? Answer with A, B or C only." --max-new-tokens 128
```

For Qwen4, use `--model Qwen4-35B-A3B` in both commands. Set `BASE` to the pinned Qwen4 snapshot and `ASSETS` to the matching Nested-MoE processor directory. Choose a new `WORK`. Use `--teacher-tokens 3072 --probe-tokens 2048` and add `--mmap-ngram` to `nmoe run`.

**Check the export.** The script loads one model at a time and compares native expert IDs, greedy predictions and logits at every input position. Omit `--image` and `--prompt` to test the arithmetic prompt.

```bash
python examples/compare_prefix.py --source "$WORK/recovered" --export "$WORK/exports/M77" \
  --match-router-shape --image examples/chart.png --prompt "Which bar is tallest? Answer with A, B or C only."
```

For both examples, `--match-router-shape` keeps the full expert bank in the parent but scores only the 77 retained router rows. This matches the projection shape of the export. By default the parent scores all 256 rows before selecting 77, so BF16 rounding can change routing decisions.

The 77-expert prefix is outside the eight training widths. Export reads the order learned in **this run**. It does not fetch a release order or revisit calibration data. One update on one question is a functional check. It gives no accuracy guarantee.

`--cpu-one-step` restricts the run to one BF16 CPU update, uses the pretrained tensors as read-only views when possible, clips the accumulated gradients globally and applies FP32 AdamW in bounded tiles. It discards optimizer moments afterward. This changes gradient storage precision and cannot be used for multi-step training. The ordinary trainer maintains FP32 master parameters and optimizer moments.

## Distributed training

Set `--batch-size` to a multiple of the total number of processes, no larger than your sample count. Each process handles one prompt at a time. The loss is normalized by the total number of teacher response tokens across all processes. The learning rate starts at zero, so use `--fixed-lr` for a one-step check.

The following **single-node** example uses eight visible GPUs and a shared directory. Check the memory guidance below first. The same script accepts all eight model IDs.

```bash
NPROC_PER_NODE=8 bash examples/train.sh all \
  --model Qwen3.5-35B-A3B --base "$BASE" --assets "$ASSETS" \
  --data /datasets/my-images/questions.jsonl --work-dir runs/my-model \
  --calibration-data /datasets/my-images/calibration.jsonl --calibration-rows 300 \
  --batch-size 128 --steps 125 --device cuda --dtype bfloat16 --save-every 25
```

For two nodes, run the same command below on both. Set `NODE_RANK=0` on the first and `NODE_RANK=1` on the second. Set `MASTER_ADDR` to the first node's reachable address and use the same free port. All paths must resolve identically on each node.

```bash
export MASTER_ADDR=training-node-0
export MASTER_PORT=29500
export NODE_RANK=0
NNODES=2 NPROC_PER_NODE=8 bash examples/train.sh all \
  --model Qwen3.5-35B-A3B --base "$BASE" --assets "$ASSETS" \
  --data /datasets/my-images/questions.jsonl --work-dir /shared/runs/my-model \
  --batch-size 128 --steps 125 --device cuda --dtype bfloat16 --save-every 25
```

[The launcher](../examples/train.sh) calls `torchrun --module nmoe.training --strategy fsdp`. The equivalent single-node prefix is `torchrun --standalone --nproc-per-node=8 --module nmoe.training all --strategy fsdp`. FSDP2 shards decoder blocks, token embeddings and the language head. The vision stack stays frozen. Use `--cpu-offload` for CUDA FSDP with sufficient host memory. Set `STRATEGY=replicated` only if each worker can hold the full trainable model and optimizer. The default kernel path uses native eager attention. Use `--attention sdpa` only on backbones that support it. DeepSeek has its own attention implementation.

## Run in stages and resume

Replace `all` by the stages below with the same arguments. Run them in this order. For an explicit CPU diagnostic, apply `--cpu-one-step` only to `fit`. Use the same model, base, data selection, teacher settings, precision and ranking options throughout.

| Stage | Main output | What to check |
|---|---|---|
| `prepare` | `inputs/rows.json` | Image count, prompt lengths, reference separation. Optional `calibration/` holds separate traces. |
| `teacher` | `teacher/rows.json` | Response lengths and normal stops. Increase the generation limit for truncated examples. |
| `rank` | `order.json`, `ranking/` | Each layer has a full permutation. Check the number of response and ending positions at each boundary. |
| `fit` | `history.json`, `recovered/` | Width pair, learning rate, loss, gradient norm, probe statistics and full output checksums. |

- `--order rank` recomputes signed interaction statistics at each budget boundary. With very few samples, use `--stride 1` to avoid missing ending positions. For the **same pretrained revision** you may choose `--order release` to start from the published layer orders. This skips ordering, while recovery still uses your own teacher data.
- `--save-every 25` saves restart shards at the specified interval. `--stop-after 25` saves and exits after update 25. Reissue the original command with `--resume`, removing `--stop-after`. Keep the same strategy, world size, hyperparameters and input bytes. Only completed restart directories with matching checksums and settings are accepted. Without a restart, recovery begins at update one using any completed preparation, teacher and order files.
- To change the model, input data or training parameters, use a fresh directory. To shrink an output again, pass an intact larger export as `--source` with a strictly smaller count. Preserve its manifest and `expert_order.json`.

## Training memory

The [deployment estimates](MEMORY.md) count inference weights. Training also needs gradients, optimizer state, teacher caches and activations. For full FP32 AdamW, budget roughly **16 bytes per trainable parameter** before sharding, activations, all-gather buffers and frozen parameters. Qwen3.5-35B has 34,660,610,688 trainable parameters in this path, about **516.5 GiB** across the job for these four FP32 arrays alone. Eight evenly split ranks would start around 64.6 GiB each. Extra working memory can require more ranks, CPU offload or shorter prompts.

Checkpoints include FP32 parameters and two FP32 moments. Disk space scales with the number of snapshots. Also budget for the base, final model, each export, processed images and one hidden state per response position. For BF16 targets, the main teacher cache costs about `2 × hidden_size × response_tokens` bytes. The trainer computes the full-vocabulary forward KL in prediction-position chunks. Reduce `--chunk` for smaller logit temporaries. Reduce `--context` together with `--teacher-tokens` and `--probe-tokens` to fit shorter workloads. Activation checkpointing is on by default.

## Implementation and evidence

The [training pipeline](../src/nmoe/training/pipeline.py) uses plain PyTorch and pinned native backbone implementations. It supports unsharded execution and FSDP2. The shared loss sums both forward KLs and divides by twice the global teacher-response token count. A verified independent small-width probe blocks only the larger branch's direct expert-weight gradients on the overlap. It leaves the router and input derivatives intact.

Qwen3.8 and Qwen4 keep frozen n-gram tables on the host. GLM's pretrained FP8 blocks are expanded for recovery. DeepSeek uses pinned upstream modules with differentiable prefill, expanded projections and frozen Engram lookups. Its output restores the native FP4 expert packing with the base scales and recomputes FP8 projection scales. It retains the auxiliary prediction modules. These adapters and the generic distributed runtime can differ numerically from the research runtime.

See [validation](VALIDATION.md) for what has been run at real size and what was checked with reduced dimensions. The released results belong to the original checkpoints. Small tests, different data and new recovery runs should be reported separately.
