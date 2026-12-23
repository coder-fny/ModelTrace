# A2 原生 Prefill、Decode 与 Trace View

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
python3 -m model_trace.native --model demo-dsv2-lite --parallel examples/dcp2.json --context 1024 --artifacts captures/r0 --output r0.json
python3 -m model_trace.native --model demo-dsv2-lite --parallel examples/dcp2-rank1.json --context 1024 --artifacts captures/r1 --output r1.json
for rank in r0 r1
do
  op-model cases captures/$rank/execution_graph.json --version 2 -o captures/$rank/cases.json
done
python3 -m examples.check_dcp captures/r0 captures/r1
python3 -m model_trace.trace_view captures/r0 captures/r1 --output trace_view.json
```

### 独立采集 Prefill 和 Decode

每次执行只运行一个阶段。默认 decode。--batch-size 与原有的 --tokens 都表示请求数。--prompt-len 表示每个新请求的 prompt token 数，默认 128。--context 表示 decode 之前已计算的历史长度，默认 129。prefill 从空缓存开始，decode 单独分配历史块。两次运行不传递 KV 内容，不模拟 PD 服务间的数据传输。

```sh
python3 -m model_trace.native --model demo-dsv2-lite --parallel examples/dcp2.json --batch-size 4 --phase prefill --prompt-len 32 --artifacts captures/p --output prefill.json
python3 -m model_trace.native --model demo-dsv2-lite --parallel examples/dcp2.json --batch-size 4 --phase decode --context 31 --artifacts captures/d --output decode.json
python3 -m model_trace.trace_view captures/p captures/d --output pd.json
```

### 原生 Runner 的执行范围

`model_trace.native` 在独立进程中读取 Hugging Face 目录或 config.json。直接读取原始模型目录，采用 dtype=auto 与 dummy 权重，保留量化配置。若后端不支持该配置会报错。文本前向不运行视觉塔，不验证生成精度。部分模型需要额外文件，例如 [DSV4.1 Flash 官方配置](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash/resolve/master/config.json) 的 Engram 需要同版本 tokenizer。demo-dsv41/fetch-tokenizer.sh在联网环境执行一次，离线部署时将整个 demo-dsv41 目录复制到容器。两张 Engram 表在此配置下约占 366 GiB 主机内存。配置和 tokenizer 无需下载权重。

1. 用 EngineArgs 创建配置，NPUWorker 初始化单卡运行时，vLLM 注册表选择模型和原生 Forward。
2. 从 worker 读取 KV 规格及可用布局，按引擎的 layout、group、cache 规划流程为 KV 提供 2 GiB 预算。worker.initialize_from_config 初始化缓存和各组 MetadataBuilder。
3. 使用原生 KVCacheManager 分配块，构造一次 SchedulerOutput，按请求调度完整 prompt 或一个 decode token。NPUModelRunner.execute_model 生成设备输入、槽位和 Attention 元数据。kv_metadata.json 保存 Forward 中观察到的长度和槽位。捕获包括 Runner 准备阶段的设备工作，未执行历史 prefill，KV 内容不代表真实 prompt。
4. 自定义复合算子经 PyTorch dispatcher 调用。注册时为其原始实现添加观测范围，在内部重新启用 TorchDispatchMode，外层包装不重复计数。CANN profiler 采集设备任务。
5. 单进程物理 HCCL 初始化后，Runner 构造前注册逻辑组。TP 使用对称副本。启用 EP 时 ep=tp×dp，省略 dp 时由 ep/tp 推导。rank 为 DP 序号，ep_rank=rank×tp+tp_rank。EP 选用 Ascend 原生 AllGather 通信路径，模拟 Gather 和 ReduceScatter，不运行多卡 MC2。门控和专家计算由上游执行。执行图中的 group_rows 来自实际 GMM group_list，底层缓冲区可能有未使用的行。
6. 在并行 JSON 中设置 `"enable_force_eplb":true` 将开关传入 Ascend additional_config。默认关闭。开启时框架以确定性轮转方式覆盖门控产生的专家编号，适用于负载均衡分析，无法验证精度。单次 token 副本少于专家数时仍有空专家。Trace View 标题和算子 Details 保留该开关。

### 原生 Decode Context Parallel

[DeepSeek-V2-Lite 配置来源](https://modelscope.cn/models/deepseek-ai/DeepSeek-V2-Lite/resolve/master/config.json)。dcp 和 dcp_rank 分别是 cp 和 cp_rank 的别名。未开启 PCP 时 dcp 必须整除 tp，dcp_rank 由 tp_rank % dcp 决定。旧版手动缩短历史长度的 CP 路径已移除。当前验证范围是镜像 c105d408 的 MLA 单步解码。Qwen3.5-35B-A3B 在 TP4 DCP2 下被 Ascend 的 GQA 校验拒绝。

- 原生 KVCacheManager 接收 dcp_world_size，保留全局请求长度和位置。AscendMlaDCPMetadataBuilder 生成交错分片和写入槽位。两个 rank 分别采集，单卡 AllToAll 将发往当前 rank 的切片作为各个对称发送方的贡献。仅替代逻辑通信组的同步等分交换。没有真实跨卡传输或真实对端的数据。
- 关闭算子捕获钩子、保留 profiler 和相同虚拟通信后，rank 0 的设备任务名称与顺序逐项一致。检查脚本核对两侧历史长度之和、唯一写入位置、每层 LSE 与合并任务，并不验证推理数值。

- 未指定 --artifacts 时只保留最终 JSON。指定后另存执行图与原始采集，供 OP-Model 联调。可用 `python3 -m model_trace.trace_view 目录1 目录2 --output trace_view.json` 离线合并多组采集。设备任务与外层算子可能多对一，无法推导的 Shape 标记为 unresolved。

## 旧版 model_trace.ascend 的验证范围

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

## 层和模块归属

Runner 在每层及每个 nn.Module 的进入和退出处记录独立的 MTLayer 和 MTModule 范围，在 Triton JIT 入口记录 MTTriton 范围。导出时通过 CANN 的 async_npu 流标识回查任务的主机启动事件，再在该进程、该线程匹配嵌套范围。即使设备异步执行时主机已进入下一层，仍按启动时的层归属显示。

Chrome 的 Details 中，scope 保留匹配到的原始路径。对直接在 Attention 中执行的函数，结合 Triton 函数路径或内核名区分 Indexer 和 Compressor。没有 TorchDispatch 调用的任务保留空 dispatch_id 和 unresolved 形状。没有范围依据时不从相邻任务补层号。原始范围只用于关联，不增加设备图上的算子或耗时。

指定 --artifacts 会保留 timing.json，单位是秒。它记录从进入 Runner 到生成报告的各阶段墙钟时间，包含加载、采集、同步、解析和导出，不包含进程退出时的资源回收。profile_step 包含采集开销，不能当作推理延迟。

## 换模型验证

在同一台 A2 的同一镜像中测试了 [Qwen3.5-4B](https://modelscope.cn/models/Qwen/Qwen3.5-4B/resolve/master/config.json) 和 [Qwen3.5-35B-A3B](https://modelscope.cn/models/Qwen/Qwen3.5-35B-A3B/resolve/master/config.json) 的原始配置，每个示例目录仅含 config.json。两个模型均使用原生文本 Forward 和 BF16 dummy 权重，无需下载 tokenizer。使用新目录运行以下命令。

```bash
python3 -m model_trace.native --model demo-qwen35 --parallel examples/tp2.json \
  --tokens 4 --context 129 --artifacts outputs/tp2-a --output outputs/tp2-a/trace_view.json
python3 -m model_trace.native --model demo-qwen35 --parallel examples/tp2.json \
  --tokens 7 --context 129 --artifacts outputs/tp2-b --output outputs/tp2-b/trace_view.json
python3 -m examples.check_batch outputs/tp2-a outputs/tp2-b
python3 -m model_trace.native --model demo-qwen35-moe --parallel examples/tp2-ep64.json \
  --tokens 4 --context 129 --artifacts outputs/moe --output outputs/moe/trace_view.json
op-model cases outputs/moe/execution_graph.json --version 2 -o outputs/moe/cases.json
python3 -m examples.check_runner outputs/moe
```

- 模块发现以重复容器、子模块编号、深度和文本分支为依据。结合类名、模块路径和调用范围推导语义。新模型若含多个同等候选，入口会明确报错。仅验证了当前镜像的原生文本解码，未覆盖任意远程模型实现。
- 在单卡 worker 初始化后临时注册 TP 和专家 TP 组，以对称副本模拟 AllReduce、AllGather 和 ReduceScatter。TP2 与 EP64 对应 DP32，专家按原生 EP 组分片。此处不模拟真实多机拓扑和通信带宽。进程退出前恢复原生组。
- 单次采集按张量身份、存储视图、写目标和 Triton 参数传递批量轴，并保留已有算子规则。对融合调用的轴继承属于推断。仅有 Triton 参数时，Details 中的 triton_operands 不区分读写。未知或数据依赖维度可能保留采集值。第二次不同批量仅用于验证，运行时生成图无需两次采集。

## 分阶段采集与调用栈

原生入口默认在 Chrome Trace 的算子 Details 展示 python_stack，按调用位置到入口的顺序记录文件、行号和函数。stack_source 为 dispatcher 或 triton，关联不到时显示 unavailable。一个 Python 调用可能启动多个设备任务，这些任务可以共享同一条栈。栈中不包含 C++ 内部函数或局部变量。execution_graph.json 中节点的 python_stack_id 引用顶层 python_stacks 表。分发 trace 前请检查栈中的本地路径。

以下示例均使用 Qwen3.5-35B-A3B 的原生 decode、dummy 权重和虚拟 EP64。

```sh
python -m model_trace.native --model demo-qwen35-moe --parallel examples/pp2-first.json --pp-output stage.safetensors --artifacts stage0 --output stage0.json
python -m model_trace.native --model demo-qwen35-moe --parallel examples/pp2-last.json --pp-input stage.safetensors --artifacts stage1 --output stage1.json
python -m model_trace.trace_view stage0 stage1 --output trace_view.json
```

- PP 使用 vLLM 的 get_pp_indices 选择连续层。两次采集分别覆盖第 0–19 和 20–39 层，以文件传递 hidden_states 和 residual。后续阶段必须传入上游文件。各阶段步号从零开始。
- SP 用 examples/sp2.json 开启原生 FlashComm1。要求 sp 等于 tp，pp 为 1，bs 能被 sp 整除。TP2、DP32、EP64、bs=4 时本地 2 行，EP 聚合到 128 行，top-k=8 的路由缓冲区为 1024 行。本 rank 的四个专家各处理 4 行。

可对每个采集目录执行 `op-model cases execution_graph.json -o cases.json`，随后在仓库根目录运行 `python -m examples.check_runner 采集目录`。检查覆盖调用引用、KV 长度、分层和轨道对齐。needs_adapter 表示仍需单算子执行适配。
