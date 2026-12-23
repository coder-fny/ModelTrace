# ModelTrace

在 CPU 上分析 vLLM 模型主干的一次静态 Decode Forward。使用 FakeTensor 推导张量形状，通过 FX 记录数据依赖，用 Profiler 生成 Perfetto 时间线。模型追踪无需下载权重。

**适用范围**　可查看当前输入路径的算子、张量、部分矩阵计算量和模拟 EP 通信量。静态时间线上每个算子固定占 1 μs。请勿据此推断设备延迟、峰值显存或扩卡收益。

[架构与实现](docs/architecture.md) · [运行指南](docs/usage.md) · [Qwen EP 样例](tests/fixtures/runs/qwen-ep/) · [贡献指南](CONTRIBUTING.md)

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

## 生成新模型报告

需要另行准备 CPU 版 vLLM 和外部包 `vllm_trace`。本仓库不包含该适配器。详见[环境与依赖](docs/usage.md#环境与依赖)。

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
