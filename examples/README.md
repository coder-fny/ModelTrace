# 示例导航

在仓库根目录通过 `python -m examples.<模块名>` 运行 Python 示例。基础安装只包含 ModelTrace，以下脚本随源码分发。

| 场景 | 文件 | 环境与边界 |
| --- | --- | --- |
| 小模型捕获 | [capture.py](capture.py) | CPU PyTorch，无需 vLLM |
| 单卡与逻辑并行 | [single.json](single.json)、[ep64.json](ep64.json)、[dcp2.json](dcp2.json) | 与 `model_trace.native --model` 配合使用，详见[设备文档](../docs/ascend.md) |
| 启动命令 | [A2 BF16](dsv41-ep64.serve)、[A5 POD W4A4](dsv41-a5-pod.serve) | 两个设备示例使用不同的量化和并行配置 |
| 执行图校验 | [check_runner.py](check_runner.py)、[check_kernel_shapes.py](check_kernel_shapes.py) | 使用已生成的真实设备产物 |
| 完整 Forward 计时 | [measure_prefill.py](measure_prefill.py) | DSV4.1 Flash 单卡模拟 EP8，2 次预热、10 次 Event 计时、5 次独立 Profiling |
| MegaMoE 微基准 | [bench_pod_ep8.py](bench_pod_ep8.py) | A5 专用，8 进程模式会实际使用 8 张卡并执行跨卡通信 |
| 单算子性能回放 | [cache_prefill.py](cache_prefill.py)、[measure_bound.py](measure_bound.py) | 需要独立的 OP-Model、性能库、原始执行图及匹配的运行环境 |

## 实验记录

`compare_*.py`、`project_prefill.py`、`prefill_report.py` 和 `interpolate_prefill.py` 是特定实验的分析脚本，部分路径和校准比例对应原采集目录。原始 Profiling、性能库、模型资源和控制张量未随仓库分发。使用这些脚本前请先核对输入文件与实验配置。单卡模拟的 Forward 数据与真实 EP8 融合算子的测量范围不同。
