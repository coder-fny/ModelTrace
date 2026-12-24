# 架构与实现

![ModelTrace 执行流程](model-trace-serve.svg)

[高清流程图](model-trace-serve.png) · [配置文件入口](model-trace-flow.svg) · [原架构总览](model-trace.svg)

[Ascend 采集入口](ascend.md#从模型配置生成-chrome-设备时间轴)每次运行一个阶段。比较 Prefill 和 Decode 时，分别采集并保存两份 `trace_view.json`。单卡使用占位权重和虚拟通信，适合检查算子顺序与逻辑 Shape，不能据此验证多卡数值或性能。

## 代码分层

包根目录保留命令入口。沿着一次原生采集，可以从 `native.py` 进入 `engine/runner.py`，再从 `graph/correlation.py` 跟到 `trace_view.py`。

| 包 | 职责 |
| --- | --- |
| [engine](../model_trace/engine/) | 解析启动参数，创建 Runner，用原生 KV 管理器构造调度步骤 |
| [parallel](../model_trace/parallel/) | 管理逻辑进程组、专家分配和通信模拟 |
| [recording](../model_trace/recording/) | 捕获算子调用、控制张量、Triton 读写和指针关系 |
| [graph](../model_trace/graph/) | 读取设备任务，关联调用与 Kernel，生成执行图和 Shape 信息 |
| [view](../model_trace/view/) | 排布实际执行轨道和理想依赖路径，生成 Trace Event |
| [cpu](../model_trace/cpu/) | 运行 FakeTensor、Meta 和静态分析 |
| [legacy](../model_trace/legacy/) | 隔离旧版稀疏注意力回放逻辑 |

## 从 vLLM 启动命令导入配置

可直接输入 `vllm serve` 命令文本，复用对应版本的 vLLM 参数解析器读取模型路径、并行配置和引擎选项。只解析参数，不执行 shell 或启动服务。对无法复现的选项明确提示，并列出单卡采集对原配置的覆盖项，例如占位权重与单进程物理 DP。Ascend 自行选择通信路径。模拟通信按调用合并为一格并标注 [sim]，融合算子通过实际设备记录识别。

采集时另选目标 rank、阶段、bs 和序列长度。服务并发上限不能确定某一步的实际批量。启动命令入口复用本地模型目录，无需额外提供并行 JSON。见[运行示例](ascend.md#从-vllm-启动命令采集)。

## 与 OP-Model 的接口

[模型采集、单算子回放与性能预测架构图](model-performance-architecture.svg) 展示两个项目的分工。ModelTrace 导出执行图和设备任务，OP-Model 负责管理用例和性能样本。离线形状示例不产生设备测量值。

## CPU 静态分析流程

```mermaid
flowchart TD
  A[本地 config.json] --> B[auto_trace.discover]
  B --> C[trace.run]
  C --> D[vLLM 模型解析与 FakeTensor 初始化]
  D --> E[capture_forward]
  E --> F[report.analyze]
  E -. 缺少 Fake 实现 .-> G[adaptation.Adaptation]
  G -. 验证通过后重试 .-> E
  D --> H[profile_forward]
  H --> I[timeline.static_trace]
  I --> J[trace.json]
  F --> K[auto_trace.export]
  K --> L[执行图、覆盖率、生命周期]
  B -. DeepSeek 限定回退 .-> M[dsv41.simulate]
  M --> K
  M --> J
```

## 从配置到执行图

1. [auto_trace.py](../model_trace/auto_trace.py) 读取模型声明。[trace.py](../model_trace/trace.py) 用 EngineArgs 和 get_model_architecture 解析实际类。注册表可能返回 Transformers 通用类，检查 coverage.json 的 resolved。
2. 单进程 Gloo 初始化真实 world size 1，TP 和 PP 都为 1。对每组 tokens 和 EP，在 FakeTensorMode 中构建模型。每条序列只解码一个新 token，position 设为 context。没有真实 Attention Metadata、KV 分配、调度、采样或 logits。
3. 内置 [capture_forward](../model_trace/cpu/capture.py) 返回 FX 节点。根据输入、输出、权重、依赖和来源标记计算静态指标。另一次独立 Forward 用 Profiler 捕获作用域和算子。两种结果粒度不同，不能按序号配对。
4. [timeline.py](../model_trace/cpu/timeline.py) 过滤辅助操作和嵌套调用。每条轨道从零开始，静态作用域宽度表示其中保留的算子数量。

## FX 捕获

使用 make_fx 的 fake 模式执行一次双输入 Forward。接口保留原始算子异常，以便 Adaptation 检查并重试。inputs 按出现顺序记录位置参数和关键字参数中的 FX 引用，包括重复使用同一张量的情况。output 保存 Shape 和原有 dtype，多输出节点保留嵌套结构，图末尾的 output 节点通过 inputs 引用返回值。

weights 根据参数对象和共享存储跟踪视图。deps 包含直接输入和已知的最近写入节点。对于显式声明可写参数的算子，捕获器按底层存储保守处理，可能为互不重叠的切片添加额外依赖。未在 Schema 中声明的副作用无法可靠识别。origin、序号与工作量由调用方和报告模块补充。

## EP 与估算

[routing.py](../model_trace/parallel/routing.py) 以全局 token 顺序循环分配 top-k 个专家，专家按编号对 EP 取模放置。EP 等于逻辑 DP，全局 batch 为每 rank tokens 乘 EP。每次只追踪一个 rank。若同一命令中包含任一 EP 大于 1 的场景，整个扫描都会走虚拟专家分支。

单卡未量化 MoE 保留模型路由，用形状规则替代部分专家计算。Qwen3 MoE 虚拟 EP 保留门控投影，以 dispatch、两次 grouped_mm、SwiGLU 和 combine 模拟专家路径。模拟路由与真实得分无关。

[report.py](../model_trace/cpu/report.py) 只对 aten.mm 和模拟 grouped_mm 累加 2MNK。常规 KV 逻辑字节数为 2 × 层数 × tokens × (context + 1) × KV 头数 × 头维度 × 元素字节数。远程发送量计入 dispatch 和 combine，排除本地副本。该估算不含通信协议开销。last_direct_use 只记录最后直接引用，视图可能共享存储。

## 特定模型和自动适配

[fake_runtime.py](../model_trace/cpu/fake_runtime.py) 在 DeepSeek 初始化阶段提供 dtype 转换、Stream/Event 占位及 FP8 形状规则。仅当已解析 DeepseekV41ForCausalLM 且在 model_init 或 ep_adapter 阶段失败，非严格模式才会尝试 [dsv41.py](../model_trace/dsv41.py) 的文本代理。该代理复用模型和 Decoder 控制流，简化 Attention、mHC、MoE，省略 Engram、量化、视觉和 MTP。代理路径没有通用 report.analyze 的估算字段。

[adaptation.py](../model_trace/cpu/adaptation.py) 只接受可检查源码、直接返回白名单 torch 操作的简单 Python custom_op。用四组真实小型 CPU 输入验证元数据，包含空维度和非连续布局。通过后临时注册 Fake 实现并重新抓图。元数据验证无法保证数值正确或有状态模型可重放。
