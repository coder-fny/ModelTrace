# ModelTrace

ModelTrace 用于分析大模型推理的算子调用、张量 Shape 和数据依赖。输入一条 `vllm serve` 启动命令和一次 Prefill 或 Decode 场景，在单张 Ascend NPU 上执行目标 Rank，生成可在 Chrome 或 MindStudio 中查看的 Trace View。

[快速开始](#快速开始) · [原生采集](#原生采集) · [架构图](#整体实现架构) · [设备验收](docs/acceptance.md) · [单算子回放](docs/control-replay.md) · [贡献指南](CONTRIBUTING.md)

## 整体实现架构

`model-trace run` 从一次 Prefill 或 Decode 场景生成两组可对照的轨道。原始 Profiling 提供 Kernel 并发关系，插桩采集补充算子语义和张量依赖。

[![ModelTrace 架构与执行流程，涵盖原生前向、算子捕获、Kernel 关联、并发校验与执行图导出](docs/modeltrace-architecture.svg)](docs/modeltrace-architecture.svg)

[放大查看架构图](docs/modeltrace-architecture.svg) · 图中第 6、7 步用 `model-trace demo` 的六个合成算子演示并发与依赖关系。图中区间仅作示意。

<details>
<summary>查看简版流程图</summary>

```mermaid
flowchart TD
    CLI["vllm serve 启动命令"] --> Parse["vLLM 原生参数解析"]
    Config["模型配置 + 并行配置"] --> Engine["EngineArgs · VllmConfig"]
    Parse --> Engine
    Engine --> Worker["NPUWorker · 单卡加载占位权重"]
    Worker --> KV["原生 KV Cache 规划与分配"]
    Scene["目标 Rank · Prefill / Decode<br/>请求数 · 输入长度 · 历史长度"] --> Batch["构造 SchedulerOutput"]
    KV --> Runner["NPUModelRunner.execute_model<br/>MetadataBuilder → 原生 Forward"]
    Batch --> Runner
    Comm["逻辑进程组 · 模拟跨卡通信"] -.-> Runner
    Runner --> Baseline["关闭插桩 · Ascend Profiler"]
    Runner --> Capture["入口发现与语义采集<br/>Module Hook · TorchDispatch · Triton"]
    Baseline --> Raw["profiling.json<br/>物理流与 Kernel 时间区间"]
    Capture --> Graph["execution_graph.json<br/>算子、Shape、调用栈与读写依赖"]
    Capture --> Device["device_graph.json<br/>Kernel 与算子的对应关系"]
    Raw --> Match["逐流匹配 Kernel<br/>核对名称、类型、顺序和可见 Shape"]
    Device --> Match
    Match --> Actual["Actual · 压缩真实并发区间<br/>每条轨道独立展示模块、算子和 Kernel"]
    Graph --> Actual
    Graph --> Ideal["Ideal · 按张量依赖排列算子"]
    Actual --> View["trace_view.json<br/>MindStudio Insight / Chrome Tracing"]
    Ideal --> View
    Graph -.-> Replay["可选 OP-Model 联调<br/>用例去重、独立回放、结果核对"]
    classDef native fill:#dcfce7,stroke:#15803d,color:#14532d
    classDef sim fill:#fef3c7,stroke:#b45309,color:#78350f
    classDef output fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class Worker,KV,Runner native
    class Comm sim
    class Raw,Graph,Device,View output
```

</details>

[实现细节](docs/architecture.md) · [示例与模型配置](examples/README.md) · [实验性 CPU 路径](docs/cpu-ascend.md)

**如何解读结果**　`model-trace run` 逐流核对 Kernel 后，实际执行流使用原始 Profiling 的重叠关系和插桩采集的算子信息，理想数据流按 Operator 张量依赖排列。两者都使用压缩坐标。查看设备耗时请使用原始 Profiling。单卡模拟采用占位权重，跨卡数据交换在本地模拟，无法据此验证多卡通信耗时或模型数值精度。

## 快速开始

在仓库根目录使用 Python 3.10 或更高版本。推荐 Python 3.12。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
model-trace demo --output outputs/demo
```

在 MindStudio Insight 的 Timeline 或 Chrome 的 `chrome://tracing` 中加载 `outputs/demo/trace_view.json`。示例用六个合成算子演示分支与汇合，无需 PyTorch、NPU 或权重。示例中的并发和时间均为示意。

- 展开 **Actual** 查看按并发峰值分配的三条逻辑轨道。实机采集时可在详情中查看物理流、Shape 和调用栈。
- 展开 **Ideal** 查看按数据依赖排列的 Operator。两组按层边界对齐，图中横轴用于展示顺序和并发。真实计时请查看独立的 `profiling.json`。

| 目标 | 入口 | 额外环境 |
| --- | --- | --- |
| 生成合成示例的 Trace View JSON | `model-trace demo` | 无 |
| 捕获小型 PyTorch 模型 | `python -m examples.capture` | PyTorch、NumPy |
| 静态分析本地 Decode 路径 | `model-trace --model …` | 兼容的 CPU vLLM |
| 采集单次原生 Forward | `python -m model_trace.native` | Ascend 推理环境 |
| 分别采集基线和语义图并验收 | `model-trace run` | Ascend 推理环境 |
| 生成用例并检查独立回放 | `model-trace run --replay` | 另需 OP-Model |

## 原生采集

请在已配套安装 CANN、PyTorch、torch-npu、vLLM、vLLM Ascend 和所需模型插件的环境中运行。安装本项目不会替换这些组件。示例路径相对于仓库根目录，每次使用新的输出目录。只使用可信的模型目录和插件。

### 单次 Decode

```bash
python -m model_trace.native --model examples/demo-qwen2 --parallel examples/single.json \
  --phase decode --batch-size 4 --context 128 \
  --artifacts outputs/qwen2 --output outputs/qwen2/trace_view.json
```

也可传入 `--serve-file` 或 `--serve-command` 代替模型和并行 JSON。启动命令交给 vLLM 解析，不执行 shell 或启动服务。查看[并行配置与设备示例](docs/ascend.md)。

### A5 单卡 Prefill 与一致性验收

[示例启动命令](examples/dsv41-a5-pod.serve) 使用逻辑 EP8、POD W4A4 和 DeepGEMM。需要支持这些扩展的 A5 镜像。部分模型路径需要 tokenizer，可先运行 `bash examples/demo-dsv41/fetch-tokenizer.sh` 下载并校验文件。

```bash
model-trace run --serve-file examples/dsv41-a5-pod.serve \
  --device 0 --rank 0 --phase prefill --batch-size 1 --prompt-len 4096 \
  --load-format dummy --require-pod --verify --output outputs/a5-prefill
```

这里的 `--batch-size 1` 表示一条请求，`--prompt-len 4096` 表示该请求的输入长度。Prefill 默认复用同一 ModelRunner，先发现底层入口，随后采集基线，发现可捕获入口时再执行带标记的 Forward。每轮使用独立请求和 Profiler。`--separate-runners` 可选择分进程初始化。Decode 使用分进程采集。

| 输出文件 | 用途 |
| --- | --- |
| `profiling.json` | 关闭 ModelTrace 插桩的原始 Ascend Profiling，仍保留单卡通信模拟 |
| `trace_view.json` | 按层、模块、Operator、Kernel 浏览实际执行流与理想数据流。点击查看 Shape、调用栈及依赖，搜索 `[sim]` 定位模拟通信 |
| `execution_graph.json` | PyTorch 调用参数、张量和读写依赖，供下游生成单算子用例 |
| `device_graph.json` | 设备任务、物理流、并发关系和 Operator 归属 |
| `acceptance.json` | 阶段耗时、调度长度、Kernel 覆盖率和逐流差异 |

`--verify` 对比设备 Kernel 名称、类型、顺序及可见的输入输出 Shape。部分设备任务不提供 Shape。关注未关联任务和缺失字段，详见[验收说明](docs/acceptance.md)。归档请保留完整目录及子目录。

`run` 在回放结束后生成最终视图。`concurrency.json` 记录每条物理流的 Kernel 数、并发峰值和重叠对核对结果。横轴经过压缩，长 Kernel 跨越多个格子以保留并发。逐流签名不一致时保留插桩视图并报告失败。指定 `--capture-timing` 可直接保留插桩视图。原始 `profiling.json`、执行图和供回放用的设备图均不改写。

已有完整采集目录可在 CPU 上重新生成，保留 `acceptance.json` 指向的采集子目录及其同级的 `baseline` 目录。

```bash
python -m model_trace.fusion outputs/a5-prefill --output outputs/a5-fused
```

### 可选的 OP-Model 联调

OP-Model 是独立项目。采集时追加 `--replay`，可通过 `--op-model-root ../op-model` 指定源码。该模式使用合成输入检查调用和输出规格，缺少必要控制值时报告 `needs_control`。已有执行图也可单独转换。

```bash
op-model cases outputs/a5-prefill/execution_graph.json --version 2 \
  -o outputs/a5-prefill/cases.json
```

[执行图格式](docs/execution-graph.md) · [控制张量与回放](docs/control-replay.md) · [示例与实验脚本](examples/README.md)

## CPU 开发与测试

```bash
python -m pip install -e '.[test]'
python -m examples.capture
python -m unittest discover -s tests -v
```

示例用 FakeTensor 和与 Ascend 路径共用的 DispatchRecorder 捕获带残差连接的 PyTorch 模型，输出 `outputs/tiny/trace_view.json` 和 `outputs/tiny/execution_graph.json`。测试使用小模型和运行时生成的合成数据，无需 NPU。

在 CPU vLLM 环境中，ModelTrace 通过框架解析模型并执行 FakeTensor Forward。初始化或执行失败时，查看 `coverage.json` 中的阻塞阶段。示例配置位于源码仓库的 `examples/`，安装 wheel 后也可以指定自己的模型目录。

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 model-trace --model examples/demo-qwen2 --output outputs/cpu
```

更多说明见 [CPU 运行指南](docs/usage.md) 和 [架构与实现](docs/architecture.md)。根目录保留历史脚本入口，项目运行代码位于 [model_trace/](model_trace/)。

### CPU 与 NPU 的 Operators 核对

CPU 静态分析成功后也生成 `trace_view.json`。等宽切片表示调用顺序，连线表示记录到的依赖。CPU 端没有设备 Kernel 或并发实测。CPU vLLM 仍走 FX，可能包含视图操作和形状代理，也可能缺少 Ascend 融合、Triton 和底层调用。

使用同一模型、阶段、并行配置和输入场景的两份文件进行核对。

```bash
python -m model_trace.operators npu/trace_view.json cpu/trace_view.json
```

工具按实际轨道中算子首次出现的顺序比较名称、次数、输入输出 Shape、dtype 和上游调用位置。它会展开并发切片，按场景与节点去重，忽略 Ideal 轨道。出现差异时返回 1 并输出首个差异。调用方需自行确认场景相同。匹配仅说明上述字段一致，不能证明数值、底层实现或性能相同。

CPU Prefill、Decode 和逐调用 Meta 核对见 [CPU 验证说明](docs/cpu-ascend.md)。
