# A2 原生 Decode 与 Trace View

在已分配的 A2 容器中，从仓库根目录运行。已验证 Python 3.11、PyTorch 2.13.0+cpu、torch-npu 2.13.0.post1、vLLM 0.34.0 和 vLLM Ascend c105d408。依赖 Ascend 插件内部接口。使用独立进程，初始化单 rank HCCL 并占用可见设备 0。输出目录需为空。

```bash
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
python3 -m model_trace.ascend --model demo-qwen2 --tokens 4 --context 128 --output outputs/a2
```

打开 `outputs/a2/trace_view.html`。只需采集一次。默认显示 NPU 任务名和出现顺序，所有任务等宽，无时间间隙。点击任务可查看 Shape 公式和多个 Batch 的对照，输入 1 至 64 的整数可更新整张表，支持隐藏拷贝或导出 CSV。首尾 IN 和 OUT 为输入及输出阶段。

`device_trace.json` 供 Perfetto 查看，时间戳为任务序号。原始 `trace.json` 和 `dispatch.json` 仅用于重建和验证，保留原始记录。已有采集可离线运行 `python3 -m model_trace.trace_view outputs/a2 --output TraceView.html`，也可以传入多个目录切换基准。

本功能针对 demo-qwen2 的单步 Decode。逻辑输入取自与设备任务相关联的最内层算子。依据算子语义标记批量轴，权重、头数、头维和位置表保持不变。每条序列占用的 KV 页数由基准采集的块表确定，页数乘以 Batch 得到缓存首维。输出按算子规则推导，未识别的规则显示缺失。保留基准任务顺序，其他批量的拷贝任务和内核选择可能不同。物理内存格式、隐式工作区和耗时不在推导范围内。

## 从模型配置生成 Chrome 设备时间轴

在已安装 vLLM Ascend 及自定义算子的 A2 环境执行。默认输出单个 `trace_view.json`。在 `chrome://tracing` 点 Load，选择文件。每次采集显示三行。Layers 标出各层的范围，Modules 标出连续的模块区间，Operators 将所有层的设备任务按启动顺序等宽紧排。模块归属由执行图中的模块路径、算子和输入来源推断，跨层时重新分段。横轴只表示顺序，不能读作耗时。点击算子，在 Details 的 Args 中查看带 bs 的逻辑 Shape（inputs、outputs）及本次采集值（inputs_actual、outputs_actual）。bs 为本地批量。stream 保留原始流编号，order 表示本次采集中的全局任务顺序。

```bash
python3 -m model_trace.native --model demo-qwen2 --parallel examples/single.json
python3 -m model_trace.native --model demo --parallel examples/ep32.json --output moe.json
python3 -m model_trace.native --model demo-dsv41/shape.json --parallel examples/ep64.json \
    --tokens 4 --context 129 --output flash.json --artifacts captures/flash
op-model cases captures/flash/execution_graph.json -o captures/flash/cases.json
```

- 模型输入支持 Hugging Face 目录或 config.json，Flash 回放使用项目的 shape.json。默认使用随机参数。标准路径调用 vLLM 的模型注册表，要求模型采用 model.layers、self_attn.attn 和标准分页 KV。设备须能容纳本地权重与缓存。
- 并行 JSON 支持 tp、dp、ep、rank。单卡仅支持 tp=1。dp 默认为 ep，ep 必须整除 dp。rank 是逻辑 DP 编号，EP 组内编号为 rank % ep。全局批量为 bs × dp。标准 Qwen2 使用原生 Forward，Qwen3 MoE 的 EP 模拟替换专家工厂，Flash 使用下文的专用 Decoder 回放。两个 MoE 路径使用相同的本地 GMM、重复输入与均值合并，不执行跨卡通信。Flash 的压缩、位置与维度限制见下文。
- 未指定 --artifacts 时只保留最终 JSON。指定后另存执行图与原始采集，供 OP-Model 联调。可用 `python3 -m model_trace.trace_view 目录1 目录2 --output trace_view.json` 离线合并多组采集。设备任务与外层算子可能多对一，无法推导的 Shape 标记为 unresolved。

## 验证范围

- 当前仅支持 demo-qwen2 尺寸的两层 Qwen2 文本主干、1 至 64 条序列、每序列解码一个 token。FP16 权重随机初始化，历史 KV 用零填充。无调度、采样、logits、权重加载或真实服务流量。
- 使用 vLLM Ascend 算子注册、DecodeOnly 元数据、块表和每层独立 KV。预热后清零缓存，捕获第二次真实 Forward。检查输出有限、形状和逐元素一致性，以及各层缓存有非零写入。此检查针对采集前后行为一致性。
- TorchDispatchMode 记录外层算子。参数按对象及存储追踪，依赖按直接来源和 Schema 声明的写操作保守推断。自定义算子内部和隐式 KV 依赖可能不会出现在依赖列表。记录器持有中间张量，增加显存用量。
- 原始设备任务按 async_npu 流标记与主机调用关联。主机调用耗时包含记录开销，异步设备任务可以延后启动。单次记录不适合作为稳态性能基准。CPU FakeTensor 入口及其静态时间线保持独立。

## OP-Model 执行图 v1

同一次原生 Forward 导出 `execution_graph.json`。将该目录复制到安装 OP-Model 的环境后执行以下命令。检查脚本只读取文件，使用 Python 标准库。

```sh
op-model cases outputs/a2/execution_graph.json --version 2 -o outputs/a2/cases.json
python3 -m examples.check_ascend_cases outputs/a2
```

- `capture_method=torch_dispatch`，节点来源为 `ascend_dispatch`。输入在调用前保存，返回视图在调用后保存。节点的 `dispatch_id` 对应同次 `dispatch.json` 的标记编号。图中外层调用与设备任务可能一对多，也可能没有设备任务。
- 权重和外部输入有独立节点。张量身份、底层存储、步幅、偏移、参数树、显式写入与返回树沿用[图 v1 约定](execution-graph.md)。同一存储的后续读取依赖最近的声明写入。没有导出张量内容。
- Qwen2 的 Attention 按层读取实际 Decode 元数据和后端配置。Q/K/V 布局描述外层输入，缓存单独记录形状、分页表和槽位。vLLM 的 LayerName 保存为原始层名字符串。输出通过第 4 个输入写入，返回 null。隐式 KV 更新标在上下文中，未伪造参数边。
- 联调检查逐条核对 OP-Model 引用、Attention 长度、层名、写入目标、后续依赖及设备任务。用例状态 needs_adapter 表示下游还需要独立执行适配器，structural 表示视图等结构操作。导出完整度与独立性能实测是不同的验收项。
