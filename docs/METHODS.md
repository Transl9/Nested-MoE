# One order per layer, one recovery run

[简体中文](METHODS.zh-CN.md) · [Home](../README.md) · [arXiv:2612.37744](https://arxiv.org/abs/2612.37744)

The [main experiments](../results/means.csv) cover seven multimodal backbones. [Qwen4](../results/qwen4/) is an additional transfer experiment. The Nested-MoE checkpoints contain the recovered weights at full size. Their expert orders are fixed. To use a checkpoint, go directly to the [export and inference guide](INFERENCE.md).

## What runs here

| Task | Entry point | Inputs |
|---|---|---|
| Inspect the paper and follow-up results | `nmoe plan` | Installed package |
| Export and verify a physical checkpoint | `nmoe download`, `nmoe export`, `nmoe verify` | A full Nested-MoE checkpoint or, for further shrinking, an intact wider export |
| Run a model | `nmoe run` | A verified export, plus the pinned reference for DeepSeek |
| Compare masked and physical networks | [compare_prefix.py](../examples/compare_prefix.py) | Synthetic model or verified full and exported checkpoints |
| Run an update with native Qwen4 modules | [recover_qwen4.py](../examples/recover_qwen4.py) | 40-layer Qwen4 with reduced projection sizes, random weights and synthetic examples |
| Exercise ordering and joint recovery on CPU | [recover.py](../examples/recover.py) | Two small routed layers and generated inputs |
| Inspect Qwen4 expert counts and learning rates | [qwen4.py](../src/nmoe/training/qwen4.py) | No data required |
| Check Qwen4 means and score differences | [reproduce.py](../results/qwen4/reproduce.py) | Included scores on nine benchmarks |
| Recover from a pretrained backbone | [nmoe-train](TRAINING.md) | Pinned pretrained weights, processor assets and local image questions |
| Select a placement | [nmoe memory](MEMORY.md) | Expert count, GPU count and optional runtime allowance |

Training supports a single process, replicated data parallelism and FSDP2. Launch distributed runs with [torchrun](../examples/train.sh). To try the workflow, use the [four examples](../examples/starter.jsonl).

## Stage 1 · Order intact experts

Begin with every routed expert present. For each layer, measure the contribution of the original top-k experts on that layer's current input. A contribution is the expert output multiplied by its routing weight. Shared experts stay in the model and are excluded from the deletion calculation.

Let `G[i,j]` be the sum of pairwise inner products between contributions from experts `i` and `j` over the selected positions. For a deleted set `D`, adding expert `e` changes the squared reconstruction error by

```text
G[e,e] + 2 × sum(G[e,j] for j in D).
```

The cross terms retain their signs. A negative cross term can reduce the cost of a deletion, but the full expression determines the change. We track separate statistics on all observed positions, on reasoning and answer endings, and on the response positions used as a reference. Each candidate must preserve at least as much normalized energy at the endings as on the reference positions. Among admissible candidates choose the lowest all-position cost. When none qualify, prefer the highest ending retention. Resolve ties by native ID.

As the retained pool shrinks, earlier layers change the inputs reaching later ones. At every chosen boundary, collect fresh statistics with the current subnet, replay earlier deletions against those statistics and continue. Reverse the resulting deletion order to obtain the retention order. See [the greedy core](../src/nmoe/ranking/core.py) and the [Qwen4 collector interface](../src/nmoe/ranking/qwen4.py).

For Qwen4 the calibration pass used 300 examples from Vision-SR1-47K. The stride-four grid contained 158,026 positions, including 390 endings. The order was learned before recovery. **Export never repeats calibration**, including when the requested size lies between the training sizes.

## Stage 2 · Share supervision and protect a correct response

For each prompt, a frozen full teacher generates one offline response. At every update, sample two distinct widths. The two students share the same parameters and receive the same teacher prefixes. The loss is the sum of both full-vocabulary forward KL terms over the scored response tokens, divided by twice the number of those tokens.

An independent generation by the smaller subnet determines whether protection applies. It receives no gradient. The checker requires a valid final answer and a supported reference. On a pass, suppress only the larger subnet's direct weight-gradient contributions on the overlapping routed experts for that prompt. Keep the input gradient, router gradients, the smaller subnet's updates and the non-overlap expert updates. The mask leaves both forward losses unchanged.

- [Distillation](../src/nmoe/training/distill.py) computes the KL in chunks and supports vocabulary-parallel reductions.
- [Recovery](../src/nmoe/training/recovery.py) implements the direct weight-gradient mask and a readable unsharded top-k layer.
- [Final-answer checker](../src/nmoe/training/reference_verifier.py) implements Qwen4's control-token boundaries and exact supported reference rules. Its token IDs are specific to this tokenizer.

Run both stages on CPU with a small classification problem. The two-layer example uses generated observations, 30 updates and a held-out five-expert prefix. It tests the ranking refresh, the overlap mask and the nested sets.

```bash
python -m pip install '.[research]'
python examples/recover.py
```

### Run the native Qwen4 example

```bash
python -m pip install '.[infer,vision]'
python examples/recover_qwen4.py
python examples/compare_prefix.py --experts 16 77 128
```

The first example uses Transformers modules with 40 routed layers, 256 experts per layer and top-8 routing. The projections and vocabulary are small. The [native collector](../src/nmoe/ranking/native_qwen.py) recomputes signed expert contributions at the sampled positions as the subnet shrinks. The [two backward passes](../src/nmoe/training/native_qwen.py) operate on one prompt at a time. A hook on each fused expert parameter filters only the larger branch's contribution before it is added to the existing gradient. [Tests](../tests/test_native.py) compare this gradient against separately computed branches.

After one update at widths 32 and 128, the example physically compacts each layer to 77 experts, saves the result to a temporary directory and reloads it. It then checks predictions against the restricted model. The second example exercises the release file exporter on a separate small Qwen3.5 checkpoint.

The synthetic probe checks a single predicted token against a frozen teacher token. Real training uses the answer checker and source references. To use your own inputs with `backward_prompt`, provide detached teacher logits, an unshifted label sequence with the prompt masked to `-100`, and the outcome of an independent probe. For gradient accumulation pass the total scored token count across all prompts in that optimizer step. These reference functions expect unsharded expert tensors and no gradient checkpointing. The small models test implementation correctness only.

## The Qwen4 schedule

Run `python -m nmoe.training.qwen4 schedule.json` to replay the two expert counts (`P` and `A`) and learning rate (`lr`) at each of the 125 Qwen4 updates. The array follows the step order in [draws.csv](../results/qwen4/draws.csv).

To generate a sample order for your own data, supply at least 128 examples through one of these options.

- `--num-examples 1024` adds shuffled row indices. Replace 1024 with your sample count.
- `--lengths lengths.json` also assigns work by sequence length. Provide a JSON array of positive integers in input order. Each value counts the tokens in one prompt and its teacher response combined.

We froze the vision encoder, aligner, n-gram table and discrete sparse attention indexers. See the [recipe](../results/qwen4/recipe.json) for teacher generation, optimizer and evaluation settings, and the [training guide](TRAINING.md) to train your own model.

## What a physical export changes

For a requested count `b`, take the first `b` experts from the ranked list in each routed layer. Sort those IDs in ascending native order for compact storage. Slice both the experts and the router using that same list. No channel within an expert is cut. The compact numbering can change when a prefix expands. The underlying native sets remain nested.

The exporter's [layout rules](../src/nmoe/layout.py) cover fused expert stacks, separate per-expert tensors, router biases and quantization scales. GLM preserves the three initial dense layers. DeepSeek retains its separate DSpark branch. [Export checks](../tests/test_export.py) exercise all eight geometries on small inputs.

To compare a physical export against a live full router restricted to the same set, install the inference dependencies and run the example below. The default uses random weights with 40 routed layers, 256 experts per layer and top-8 routing, with small projections. It checks logits and greedy predictions at all 12 input positions. It runs offline.

```bash
python -m pip install '.[infer,vision]'
python examples/compare_prefix.py
```

For a real checkpoint, use [verified source and output folders](INFERENCE.md#download-and-export). Each of the eight backbones accepts either a full release and its export or a [recovery](TRAINING.md) and its own export. For DeepSeek, pass `--reference-dir` as in [the CPU example](INFERENCE.md). It returns final-position logits and routes for all input tokens. The other seven return all input-position logits. The command performs two CPU forwards sequentially. It requires enough host memory to load the full model. It compares native router IDs, next-token predictions and logits for the chosen prompt.

```bash
python examples/compare_prefix.py --source full/Qwen4-35B-A3B --export exports/M80 \
  --image examples/chart.png --prompt "Which bar is tallest? Answer with A, B or C only."
```

A forward comparison is input- and implementation-specific. Different devices, kernels, data types or tie handling can introduce numerical differences. Use the release checksums to verify file identity separately.
