# Check your installation and exports

[简体中文](VALIDATION.zh-CN.md) · [Home](../README.md) · [Training](TRAINING.md) · [Inference](INFERENCE.md)

## CPU check

Run these commands from the repository root with Python 3.11. Once the dependencies are installed, both tests run on CPU without downloading a checkpoint. For compatible PyTorch and torchvision builds, see the [tested Linux CPU versions](../requirements/cpu-tested.txt).

```bash
python -m pip install '.[train,test]'
python -m pytest -q tests/test_training_workflow.py tests/test_workflow.py
```

To see the steps, run `python examples/recover_qwen4.py`. It performs one joint update on a small Qwen4 model, reloads the 77-expert export from disk and checks predictions at 12 positions.

The training test uses a small, randomly initialized Qwen3.5 model and the [sample chart](../examples/chart.png). It ranks experts, trains for two updates and checks that restarting after the first update produces identical weights. Exporting 3 experts directly or via 10 gives the same files. Text and image prompts yield the same next token as the parent restricted to those experts.

The second test serves random weights on localhost. It runs the download, export, verification and generation commands. It checks that exporting 77 experts directly or via 128 produces identical files. **One skipped test is expected** unless you enable the two-process restart check.

<details>
<summary>Optional tests for distributed training and all eight architectures</summary>

```bash
NMOE_TEST_DISTRIBUTED=1 python -m pytest -q tests/test_training_workflow.py -k two_process
```

To test each architecture with its real tokenizer and image processor, set `NMOE_TEST_ASSETS` to the parent of the eight `Nested-MoE-…` folders. Each needs only the [processor files](TRAINING.md#choose-the-right-source). DeepSeek also needs the pinned `inference/` directory. These tests use reduced, randomly initialized networks, two CPU processes and a few GiB of temporary storage.

```bash
NMOE_TEST_ASSETS=/models NMOE_TEST_REFERENCE=/models/DeepSeek-V4.1-Flash/inference \
  python -m pytest -q tests/test_backbones.py
```

</details>

## Verify an export

The base install (`python -m pip install .`) is enough for the checks below. The first command needs no weights. It recomputes the selected expert IDs for all **2,198** supported sizes across eight models.

```bash
python examples/check_export.py
```

For a local export, replace `exports/M80` with your directory. `nmoe verify` checks the files against the export's own manifest. The second command also compares the layout and retained expert IDs with the [release table](../results/layouts.csv). A reference manifest hash is available for **24** exports. Your own recovery run has its own expert order and weights. Use `nmoe verify` for those.

```bash
nmoe verify exports/M80
python examples/check_export.py exports/M80
```

By default both commands hash the weight files. Use `--fast` only if you have already verified their contents.

## Shrinking an export again

For [Qwen4](../results/qwen4/), shrinking **80 → 77 → 40 → 16** produced the same file hashes as direct exports. The 77-expert model answered the chart question with `B` and the 40-expert model answered the arithmetic question with `5`. Neither prompt measures benchmark accuracy. Only the [71 evaluated sizes](../results/budgets.csv) have scores, including 15 for Qwen4.

### Check every adjacent pair offline

With a complete local checkpoint, compare the byte ranges for every adjacent pair without writing submodels. Add `--experts 80 77 40 16` to check just that sequence.

```bash
python examples/check_nested.py --model Qwen4-35B-A3B --source full/Qwen4-35B-A3B
```

To compare actual predictions and routing decisions, run [compare_prefix.py](METHODS.md) on the full checkpoint and its export.

## Run a real prompt

After installing the [inference dependencies](INFERENCE.md#install), use a verified Qwen4 export. Substitute the path to your own model.

```bash
nmoe run --source exports/M80 --device cpu --max-new-tokens 256 \
  --prompt "What is two plus three? Answer with just the number."
nmoe run --source exports/M80 --device cpu --max-new-tokens 256 \
  --image examples/chart.png --prompt "Which bar is tallest? Answer with A, B or C only."
```

We checked both questions on 24 exports from all eight models on CPU. All returned the expected final answers. DeepSeek used the [reference implementation](INFERENCE.md#deepseek-v41-flash). The download and resume tests used a local HTTP mirror of the model files. We have not tested delivery from the live Hub or multi-GPU serving.
