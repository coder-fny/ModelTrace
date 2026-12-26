# ModelTrace

ModelTrace 用于分析大模型推理的算子调用、张量 Shape 和数据依赖。输入一条 `vllm serve` 启动命令和一次 Prefill 或 Decode 场景，在单张 Ascend NPU 上执行目标 Rank，只交付 `trace_view.json` 和 `execution_graph.json`。前者用于 Chrome 或 MindStudio，后者包含可供 OP-Model 消费的调用、张量和调度信息。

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
    Baseline --> Raw["临时基线 · 物理流与 Kernel 区间"]
    Capture --> Calls["算子、Shape、调用栈与读写依赖"]
    Capture --> Device["临时设备图 · Kernel 与算子的对应关系"]
    Raw --> Match["逐流匹配 Kernel<br/>核对名称、类型、顺序和可见 Shape"]
    Device --> Match
    Match --> Actual["Actual · 压缩真实并发区间<br/>每条轨道独立展示模块、算子和 Kernel"]
    Match --> Graph["execution_graph.json<br/>调用语义与设备调度"]
    Calls --> Graph
    Graph --> Actual
    Graph --> Ideal["Ideal · 按张量依赖排列算子"]
    Actual --> View["trace_view.json<br/>MindStudio Insight / Chrome Tracing"]
    Ideal --> View
    Graph -.-> Replay["外部 OP-Model · 用例与回放"]
    View -.-> Analyze["外部 ModelOpt · 优化分析"]
    classDef native fill:#dcfce7,stroke:#15803d,color:#14532d
    classDef sim fill:#fef3c7,stroke:#b45309,color:#78350f
    classDef output fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    class Worker,KV,Runner native
    class Comm sim
    class Graph,View output
```

</details>

[实现细节](docs/architecture.md) · [示例与模型配置](examples/README.md) · [实验性 CPU 路径](docs/cpu-ascend.md)

**如何解读结果**　`model-trace run` 逐流核对 Kernel 后，实际执行流使用原始 Profiling 的重叠关系和插桩采集的算子信息，理想数据流按 Operator 张量依赖排列。两者都使用压缩坐标。设备任务的原始起点、时长与物理流保留在执行图的 `device_graph.nodes`。单卡模拟采用占位权重，跨卡数据交换在本地模拟，无法据此验证多卡通信耗时或模型数值精度。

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
- 展开 **Ideal** 查看按数据依赖排列的 Operator。两组按层边界对齐，图中横轴用于展示顺序和并发。实际采集的设备时间保存在执行图，示例中的任务均为合成数据。

| 目标 | 入口 | 额外环境 |
| --- | --- | --- |
| 生成合成示例的 Trace View JSON | `model-trace demo` | 无 |
| 捕获小型 PyTorch 模型 | `python -m examples.capture` | PyTorch、NumPy |
| 静态分析本地 Decode 路径 | `model-trace --model …` | 兼容的 CPU vLLM |
| 采集单次原生 Forward | `python -m model_trace.native` | Ascend 推理环境 |
| 分别采集基线和语义图并验收 | `model-trace run` | Ascend 推理环境 |

## 项目边界

ModelTrace 只负责采集、关联、校验和展示。OP-Model 根据执行图生成用例、去重、回放和管理实测结果。独立的 ModelOpt 读取 Trace View 与基线测量做优化分析。采集端无需安装这两个项目。

标准命令的 `--output` 使用新目录或空目录。采集和校验完成后一起发布两个 JSON，失败信息输出到终端。对照 Profiling、调度记录及中间图在临时目录中处理，退出时清理。

## 原生采集

请在已配套安装 CANN、PyTorch、torch-npu、vLLM、vLLM Ascend 和所需模型插件的环境中运行。安装本项目不会替换这些组件。示例路径相对于仓库根目录，每次使用新的输出目录。只使用可信的模型目录和插件。

### 单次 Decode

```bash
python -m model_trace.native --model examples/demo-qwen2 --parallel examples/single.json \
  --phase decode --batch-size 4 --context 128 \
  --output outputs/qwen2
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

| 核心产物 | 用途 |
| --- | --- |
| `trace_view.json` | Actual 显示真实并发，Ideal 显示算子依赖。点击查看 Shape 和调用栈，搜索 `[sim]` 定位模拟通信 |
| `execution_graph.json` | 算子调用、输入输出、原地写入和依赖。Ascend 采集在 `device_graph` 内嵌 Kernel、流和调度 |

`run` 在 `trace_view.json` 内记录 `verification`，核对设备 Kernel 名称、类型、顺序和可见 Shape。默认使用原始 Profiling 的并发关系，核对结果在 `concurrency` 中。执行图与视图共用对齐后的设备调度。`--verify` 对未关联任务和逐流差异报错。`--capture-timing` 改用插桩时间。设备时长用 `duration_us`，图上宽度是压缩坐标。

底层诊断入口及历史归档转换见[设备验收说明](docs/acceptance.md)。只有显式指定底层 `--artifacts` 时才保留原始调试文件。

### 与 OP-Model 联调

在 OP-Model 环境中读取执行图，生成的用例和测量留在独立工作目录。

```bash
mkdir -p outputs/replay
op-model cases outputs/a5-prefill/execution_graph.json --version 2 -o outputs/replay/cases.json
op-model replay outputs/replay --device npu --synthetic
```

只对可信输入运行回放。默认不采集实际控制值。需要受约束输入时，参见[控制张量与回放](docs/control-replay.md)。[执行图格式](docs/execution-graph.md) · [示例](examples/README.md)

## CPU 开发与测试

```bash
python -m pip install -e '.[test]'
python -m examples.capture
python -m unittest discover -s tests -v
```

示例用 FakeTensor 和与 Ascend 路径共用的 DispatchRecorder 捕获带残差连接的 PyTorch 模型，输出 `outputs/tiny/trace_view.json` 和 `outputs/tiny/execution_graph.json`。测试使用小模型和运行时生成的合成数据，无需 NPU。

在 CPU vLLM 环境中，ModelTrace 通过框架解析模型并执行 FakeTensor Forward。覆盖情况记录在执行图的 `coverage` 中。初始化或执行失败时查看终端输出。示例配置位于源码仓库的 `examples/`，安装 wheel 后也可以指定自己的模型目录。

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
