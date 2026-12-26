# 运行指南

## 环境与依赖

使用 Python 3.10 或更高版本。项目调用框架私有接口，升级后需要重新验证。建议在已有兼容环境执行 `python -m pip install -e .`，避免改动已有框架版本。

使用内置 model_trace.cpu.capture 只需要 PyTorch。以下命令检查 vLLM 环境。

```bash
python -c 'from model_trace.cpu.capture import capture_forward; import torch, vllm; print(torch.__version__, vllm.__version__)'
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
```

## 命令

```bash
model-trace --model examples/demo --tokens 4 --context 128 --output outputs/first
model-trace --model examples/demo --ep 8 64 --tokens 4 64 --output outputs/multi
model-trace --model examples/demo-qwen2 --phase prefill --tokens 128 --output outputs/dense
```

每个目录只包含 `execution_graph.json` 和 `trace_view.json`。使用 `model-trace` 或 `python -m model_trace` 运行相同的命令。输出位置必须为新目录或空目录。

## 覆盖与规则

执行图的 `coverage` 记录调用来源、直接 Meta 支持和已验证的规则。`partial` 表示含模拟或适配路径。CPU 端不会测量设备执行时间。失败时终端会显示阻塞阶段和适配记录。可以复用既有规则清单，或将上一份执行图直接传给 `--rules`。

```bash
model-trace --model examples/demo --rules outputs/first/execution_graph.json --output outputs/replay
```
