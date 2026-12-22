# 检查安装与导出结果

[English](VALIDATION.md) · [首页](../README.zh-CN.md) · [训练](TRAINING.zh-CN.md) · [部署与推理](INFERENCE.zh-CN.md)

## CPU 自检

在仓库根目录运行以下命令。建议使用 Python 3.11，PyTorch 和 torchvision 的版本可参考 [Linux CPU 测试环境](../requirements/cpu-tested.txt)。装好依赖后，两项测试都能在 CPU 上离线运行，无需下载模型权重。

```bash
python -m pip install '.[train,test]'
python -m pytest -q tests/test_training_workflow.py tests/test_workflow.py
```

想看每一步的输出，可以运行 `python examples/recover_qwen4.py`。它在小型 Qwen4 上做一次联合训练，再从磁盘重新加载 77 专家版，比较 12 个位置的预测。

第一项测试用随机初始化的小型 Qwen3.5 和[示例图](../examples/chart.png)给专家排序，训练两步。第一步后暂停再恢复，得到的权重应与连续训练完全一致。直接导出 3 个专家，或先导出 10 个再缩到 3 个，得到的文件也应相同。对文本和图文两种输入，导出模型预测的下一词元都应与只允许使用相同专家的完整模型一致。

第二项测试在本机启动临时服务，提供随机权重，依次检查下载、导出、校验和生成。直接导出 77 个专家，与先导出 128 个再缩到 77 个，得到的文件应相同。默认跳过双进程断点恢复测试，看到 **`1 skipped`** 属于正常情况。

<details>
<summary>可选测试（双进程训练和八种模型结构）</summary>

```bash
NMOE_TEST_DISTRIBUTED=1 python -m pytest -q tests/test_training_workflow.py -k two_process
```

要用各模型的真实分词器和图像处理器做测试，请把 `NMOE_TEST_ASSETS` 设为八个 `Nested-MoE-…` 目录的上一级。每个目录只需放入[训练所需的配套文件](TRAINING.zh-CN.md#分清两个输入目录)。测试 DeepSeek 还需指定对应版本的 `inference/` 目录。测试用两个 CPU 进程运行随机初始化的小型网络，请预留几 GiB 临时空间。

```bash
NMOE_TEST_ASSETS=/models NMOE_TEST_REFERENCE=/models/DeepSeek-V4.1-Flash/inference \
  python -m pytest -q tests/test_backbones.py
```

</details>

## 校验导出文件

只需安装基础包（`python -m pip install .`）。下面这条命令无需权重，会检查八个模型支持的 **2,198** 个档位，逐层核对保留的专家编号。

```bash
python examples/check_export.py
```

已有导出模型时，把 `exports/M80` 换成自己的目录。第一条命令按导出清单检查文件是否完整。第二条还会对照[发布清单](../results/layouts.csv)核对权重布局和专家编号，其中 **24** 个导出版本还可核对清单本身的哈希值。自行训练的模型有自己的专家顺序和权重，用第一条命令即可。

```bash
nmoe verify exports/M80
python examples/check_export.py exports/M80
```

两条命令默认都会读取权重文件，计算哈希值。如果之前已经核实过文件内容，可以加 `--fast` 跳过这一步。

## 从导出版本继续缩小

我们把 [Qwen4](../results/qwen4/README.zh-CN.md) 从 **80 个专家依次缩到 77、40、16 个**。每次导出的文件都与从完整模型直接导出的文件一致。77 专家版回答图表题得到 `B`，40 专家版回答算术题得到 `5`。这两道题只用来检查推理流程。八个模型共有 [71 个档位的基准成绩](../results/budgets.csv)，其中 Qwen4 有 15 个。

### 离线检查所有相邻尺寸

已有完整权重时，下面的命令会逐档核对分步导出和直接导出读取的字节区间，无需写出子模型。只想检查上面的四档，可加 `--experts 80 77 40 16`。

```bash
python examples/check_nested.py --model Qwen4-35B-A3B --source full/Qwen4-35B-A3B
```

要比较实际预测和路由结果，可用 [compare_prefix.py](METHODS.zh-CN.md) 分别加载完整模型和导出模型，逐个位置核对。

## 用真实权重试跑

安装[推理依赖](INFERENCE.zh-CN.md#安装)后，选择已校验的 Qwen4 导出模型。以下命令中的目录请换成自己的路径。

```bash
nmoe run --source exports/M80 --device cpu --max-new-tokens 256 \
  --prompt "What is two plus three? Answer with just the number."
nmoe run --source exports/M80 --device cpu --max-new-tokens 256 \
  --image examples/chart.png --prompt "Which bar is tallest? Answer with A, B or C only."
```

我们在 CPU 上用八个模型的 24 个导出版本分别回答这两道题，最终答案均符合预期。DeepSeek 使用[上游参考实现](INFERENCE.zh-CN.md#deepseek-v41-flash)。下载和断点续传用本地 HTTP 镜像验证。尚未测试从 Hugging Face 实际下载发布权重或用多张 GPU 提供推理服务。
