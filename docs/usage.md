# 运行指南

## 环境与依赖

历史样例使用 WSL Ubuntu、Python 3.12、PyTorch 2.14.0+cpu 和 CPU vLLM 0.34.1rc1.dev353+g94e09ea83。项目调用框架私有接口，升级后需要重新验证。建议在已有兼容环境执行 `python -m pip install -e .`，避免改动已有框架版本。

使用内置 model_trace.capture 只需要 PyTorch。普通 vLLM 路径无需安装 vllm_trace。DeepSeek V4.1 的 CPU 初始化仍引用 vllm_trace.fp8.ShapeKernel，如需此路径，请单独安装该模块或将其父目录加入 PYTHONPATH。以下命令检查 vLLM 环境。

```bash
python -c 'from model_trace.trace import capture_forward; import torch, vllm; print(torch.__version__, vllm.__version__)'
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
```

## 命令

以下命令从源码根目录运行。自动入口会拒绝非空输出目录。直接入口可覆盖同名文件。

```bash
python auto_trace.py --model examples/demo --tokens 4 --context 128 --output outputs/first
python auto_trace.py --model examples/demo --rules outputs/first/verified_rules.json --output outputs/replay
mkdir -p outputs
python trace.py --model examples/demo --ep 8 64 --tokens 4 64 --out outputs/graph.json
python trace.py --model examples/demo-qwen2 --ep 1 --tokens 4 --timing cpu --out outputs/dense.json
```

直接入口生成图 JSON、同名 HTML 和时间线。可用 --profile-out 单独指定时间线文件。cpu 模式记录 CPU FakeTensor 开销。自动入口固定输出静态时间线。

DeepSeek 需要另行提供带 text_config 的本地配置。可用 `python dsv41.py --config /path/to/config.json` 生成代理时间线，或使用自动入口并将 --model 指向配置目录。--strict 禁用自动回退，仍保留形状规则。--max-adapt 0 关闭自动补齐，默认最多四条。只对可信且无副作用的本地算子启用 CPU 验证。--rules 加载的清单需要重新核对源码哈希、Schema、分解和 PyTorch 版本并验证。

## 解读自动入口输出

| 文件 | 含义 |
| --- | --- |
| coverage.json、coverage_report.html | captured 表示该路径已捕获，partial 表示存在代理或回退，blocked 表示失败并退出 1 |
| execution_graph.json | 成功时记录各场景节点、依赖和元数据 |
| operator_list.json | 按算子及来源统计 FX 调用，direct_meta 只表示直接注册 |
| trace.json | 静态调用时间线 |
| tensor_lifecycle.json | 按场景记录节点创建和最后直接引用 |
| unsupported_ops.json | 能定位到名称的阻塞算子，空列表不能证明完整覆盖 |
| adaptation.json、verified_rules.json | 适配记录与成功抓图后保存的规则 |
| agent_task.json | 出现问题时生成的复现信息，可能含本机路径和堆栈，分享前先检查 |

框架占比只按捕获的 call_function 次数计算。cpu_fx 为普通框架路径，shape_rule 为形状规则，synthetic_ep 为模拟专家并行，validated_fake 为经过验证的规则，partial_text_proxy 表示整图按文本代理处理。占比不能反映设备覆盖率。
