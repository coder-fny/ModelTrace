# ModelTrace

在 CPU 上分析 vLLM 模型主干的一次静态 Decode Forward。使用 FakeTensor 推导张量形状，通过 FX 记录数据依赖，用 Profiler 生成 Perfetto 时间线。模型追踪无需下载权重。

**适用范围**　可查看当前输入路径的算子、张量、部分矩阵计算量和模拟 EP 通信量。静态时间线上每个算子固定占 1 μs。请勿据此推断设备延迟、峰值显存或扩卡收益。

[OP-Model 执行图 v1](docs/execution-graph.md) · [DSV4.1 Flash EP 模拟与 Trace View](docs/dsv41-ep.md) · [架构与实现](docs/architecture.md) · [运行指南](docs/usage.md) · [Qwen EP 样例](tests/fixtures/runs/qwen-ep/) · [贡献指南](CONTRIBUTING.md)

## 昇腾 A2 实机捕获

[统一入口与并行配置](docs/ascend.md) 调用 vLLM Ascend NPUModelRunner，由原生 KV Cache 和 MetadataBuilder 分别准备文本 Prefill 和 Decode。默认输出可由 chrome://tracing 加载的三行设备时间轴。算子等宽，Shape 在 Details 中。原生入口保留模型的量化配置并使用 dummy 权重。TP2、DCP2 示例使用 Ascend 原生 MLA 和 LSE 合并，只在单卡模拟通信。并行 JSON 的 enable_force_eplb 控制 Ascend 强制轮转路由，仅用于分析。

```bash
python3 -m model_trace.native --model demo-qwen2 --parallel examples/single.json --output trace_view.json

python3 -m model_trace.native --model demo-dsv2-lite --parallel examples/dcp2.json --phase prefill --batch-size 4 --prompt-len 32 --output prefill.json
python3 -m model_trace.native --model demo-dsv2-lite --parallel examples/dcp2.json --phase decode \
    --tokens 4 --context 1024 --output dcp.json --artifacts outputs/dcp
op-model cases outputs/dcp/execution_graph.json --version 2 -o outputs/dcp/cases.json
python3 -m examples.check_runner outputs/dcp
```

[原生 Forward 与交互式 Trace View](docs/ascend.md) 支持在装有 vLLM Ascend 的 A2 环境中执行两层 Qwen2 Decode，采集主机调用和设备任务。此入口实际使用 NPU。

```bash
python3 -m model_trace.ascend --tokens 4 --context 128 --output outputs/a2
```

打开 `outputs/a2/trace_view.html` 查看等宽排列的 NPU 任务，单次采集即可推导 Batch 1–64 的逻辑 Shape。同目录的 `execution_graph.json` 可直接输入 OP-Model v2。下文的快速开始适用于 CPU 静态分析。

## 快速开始

使用 Python 3.12，在仓库根目录执行。离线分析测试仅依赖标准库。

```bash
python3 -m unittest tests.test_analysis tests.test_auto tests.test_forward -v
```

安装命令行工具并运行包含 PyTorch 算子适配的测试。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
model-trace --help
python -m unittest discover -s tests -v
```

## 仅用 PyTorch 捕获算子图

安装上面的测试依赖后，在仓库根目录运行 `python -m examples.capture`。示例使用嵌入层、两层线性投影和残差连接，输出 `outputs/tiny/execution_graph.json` 和 `outputs/tiny/graph.html`。重复运行会覆盖这两个文件。

可以直接调用 [capture_forward](model_trace/capture.py)。传入接受两个位置参数的模型和张量，返回可序列化的 FX 节点列表。

```python
from model_trace.capture import capture_forward

nodes = capture_forward(model, ids, pos)
```

## 生成 vLLM 模型报告

需要另行准备 CPU 版 vLLM。普通抓图已内置，DeepSeek V4.1 的 FP8 初始化仍需外部 ShapeKernel。详见[环境与依赖](docs/usage.md#环境与依赖)。

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
model-trace --model demo-qwen2 --output outputs/qwen2
model-trace --model demo --ep 8 64 --tokens 4 64 --output outputs/qwen-ep
```

每次使用新的或空的输出目录。先读 `coverage.json` 检查模型解析和模拟范围，再查看 `execution_graph.json`。用 Perfetto 打开 `trace.json` 查看调用层次。

| 目录 | 内容 |
| --- | --- |
| [model_trace](model_trace/) | 模型执行、算子适配、路由与报告 |
| [demo](demo/) 和 [demo-qwen2](demo-qwen2/) | 两层 Qwen3 MoE 和 Qwen2 示例配置 |
| [tests](tests/) | 回归测试和固定输入 |
| [docs](docs/) | 架构、依赖、命令和输出说明 |
| [.github/workflows](.github/workflows/) | Python 3.12 离线测试 |

保留根目录的 `auto_trace.py`、`trace.py`、`dsv41.py` 脚本入口。生成的报告、历史运行目录和本地环境由 Git 忽略。
