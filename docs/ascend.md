# A2 原生 Prefill、Decode 与 Trace View

在已分配的 A2 容器中，从仓库根目录运行。已验证 Python 3.11、PyTorch 2.13.0+cpu、torch-npu 2.13.0.post1、vLLM 0.34.0 和 vLLM Ascend c105d408。依赖 Ascend 插件内部接口。使用独立进程，初始化单 rank HCCL 并占用可见设备 0。输出目录需为空。

```bash
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
python3 -m model_trace.ascend --model examples/demo-qwen2 --tokens 4 --context 128 --output outputs/a2
```

将 `outputs/a2/trace_view.json` 导入 MindStudio Insight 或 Chrome Tracing。以下交互功能仅适用于显式导出的旧版 HTML。默认显示 NPU 任务名和出现顺序，所有任务等宽，无时间间隙。点击任务可查看 Shape 公式和多个 Batch 的对照，输入 1 至 64 的整数可更新整张表，支持隐藏拷贝或导出 CSV。首尾 IN 和 OUT 为输入及输出阶段。

`device_trace.json` 供 Perfetto 查看，时间戳为任务序号。原始 `trace.json` 和 `dispatch.json` 仅用于重建和验证，保留原始记录。已有采集可离线运行 `python3 -m model_trace.trace_view outputs/a2 --output TraceView.html`，也可以传入多个目录切换基准。

本功能针对 demo-qwen2 的单步 Decode。逻辑输入取自与设备任务相关联的最内层算子。依据算子语义标记批量轴，权重、头数、头维和位置表保持不变。每条序列占用的 KV 页数由基准采集的块表确定，页数乘以 Batch 得到缓存首维。输出按算子规则推导，未识别的规则显示缺失。保留基准任务顺序，其他批量的拷贝任务和内核选择可能不同。物理内存格式、隐式工作区和耗时不在推导范围内。

## 从 vLLM 启动命令采集

在采集镜像里运行，命令中的模型路径相对于当前工作目录。支持直接传入一条命令，或用 `--serve-file` 读取含反斜线续行的命令文件。无需并行 JSON。命令必须使用已展开的本地路径，不能包含环境变量、管道、重定向或其他 shell 语句。请只输入可信的配置，vLLM 本身仍可加载插件和模型代码。

```bash
python3 -m model_trace.native \
  --serve-command 'vllm serve examples/demo-qwen2 --tensor-parallel-size 1' \
  --phase decode --batch-size 4 --context 129 --output qwen2.json
```

### DSV4.1 Flash EP64

[示例启动命令](../examples/dsv41-ep64.serve) 参考 vLLM Ascend 仓库的 `docs/source/tutorials/models/DeepSeek-V4.1-Flash.md`。为单张 A2 选择 TP1、DP64、EP64、块长 128、最大长度 4096 和 Ascend 强制均衡路由。原始配置包含分块 FP8，当前 A2 无法执行。示例显式使用 `--dtype bfloat16` 和 `--hf-overrides '{"quantization_config":null}'` 选择 BF16 占位权重。不会修改原配置，也不会在其他命令遇到不支持的量化时自动降级。

在联网环境运行一次 `bash examples/demo-dsv41/fetch-tokenizer.sh`，将模型目录连同 tokenizer 放到 A2。每次选用新的输出目录。采集和 OP-Model 可以在不同的机器上执行。

```bash
export OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 ASCEND_RT_VISIBLE_DEVICES=0
for phase in prefill decode; do
  d=outputs/dsv41-native-comm-ep64/$phase
  python3 -m model_trace.native --serve-file examples/dsv41-ep64.serve \
    --rank 3 --batch-size 4 --phase "$phase" \
    --artifacts "$d" --output "$d/trace_view.json" || exit 1
done
```

默认 Prefill 每条请求输入 128 个 token，Decode 每条请求设定 129 个历史 token 再输入 1 个。分别用 `--prompt-len` 和 `--context` 修改。两次采集独立，Decode 不读取上一次 Prefill 产生的 KV。

```bash
for phase in prefill decode; do
  d=outputs/dsv41-native-comm-ep64/$phase
  op-model cases "$d/execution_graph.json" --version 2 -o "$d/cases.json" || exit 1
  python3 -m examples.check_runner "$d" || exit 1
done
```

在安装 vLLM Ascend 的镜像中，运行 `python3 -m examples.check_serve` 可以单独验证原生解析器的长短参数、模型别名、DCP 和 Ascend 附加参数，无需启动推理服务。

### 参数如何生效

- 用当前安装的 vLLM `ServeSubcommand` 注册原生参数、解析并校验，再调用 `EngineArgs.from_cli_args`。不调用 serve 的启动函数。端口、API、工具调用等前端选项不参与模型前向。
- 开启专家并行时 EP = TP × DP。目标 `--rank` 是 DP 序号，优先于启动命令中的 DP rank 或起始 rank。另可指定 `--tp-rank` 和 `--pp-rank`。DCP rank 取 TP rank 对 DCP 取余。使用 Ascend 的 `additional_config` 读取 `enable_flashcomm1` 和 `enable_force_eplb`。
- 保留命令中的引擎参数，包括混合精度、块长、模型长度和调度上限。批量与序列长度另行指定。超过上限的一步请求会报错，不自动拆分。单卡覆盖项包括物理 DP、dummy 加载、仅文本模式和跳过 tokenizer 初始化。保留命令的 eager、前缀缓存和通信后端选项。日志与执行图的 `runs[0].serve_overrides` 记录实际覆盖值。资源规划沿用单卡 2 GiB KV 预算，服务端显存利用率不决定采集预算。
- 当前仅执行一次前向。不支持推测解码、跨实例 KV 传输、异步调度、动态 EPLB 或 PCP。实际可用的模型、量化与插件由采集镜像决定。仅模拟通信时各副本具有相同的局部请求形状，无法反映真实跨卡负载差异。

## 从模型配置生成 Chrome 设备时间轴

在已安装 vLLM Ascend 及自定义算子的 A2 环境执行。原生入口默认输出单个 `trace_view.json`，上方显示实测执行流，下方显示逐层理想数据流。在 `chrome://tracing` 点 Load，选择文件。每个阶段默认只执行一次 Forward。并发版的 Kernel 行数随实测峰值变化，紧凑版显示四行。Layers 标出各层的范围，Modules 标出连续的模块区间，Operators 展示 PyTorch 或 Triton 调用，Kernels 按设备顺序等宽紧排。同一次调用的连续任务共用一个 Operator 区间。模块归属由执行图中的模块路径、算子和输入来源推断，跨层时重新分段。横轴只表示顺序，不能读作耗时。点击算子，在 Details 的 Args 中查看带 bs 的逻辑 Shape（inputs、outputs）及本次采集值（inputs_actual、outputs_actual）。bs 为本地批量。stream 保留原始流编号，order 表示本次采集中的全局任务顺序。

```bash
python3 -m model_trace.native --model examples/demo-qwen2 --parallel examples/single.json
python3 -m model_trace.native --model examples/demo --parallel examples/ep32.json --output moe.json
python3 -m model_trace.native --model examples/demo-dsv2-lite --parallel examples/dcp2.json --context 1024 --artifacts captures/r0 --output r0.json
python3 -m model_trace.native --model examples/demo-dsv2-lite --parallel examples/dcp2-rank1.json --context 1024 --artifacts captures/r1 --output r1.json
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
python3 -m model_trace.native --model examples/demo-dsv2-lite --parallel examples/dcp2.json --batch-size 4 --phase prefill --prompt-len 32 --artifacts captures/p --output prefill.json
python3 -m model_trace.native --model examples/demo-dsv2-lite --parallel examples/dcp2.json --batch-size 4 --phase decode --context 31 --artifacts captures/d --output decode.json
python3 -m model_trace.trace_view captures/p captures/d --output pd.json
```

### 原生 Runner 的执行范围

`model_trace.native` 在独立进程中读取 Hugging Face 目录或 config.json。模型目录入口默认采用 dtype=auto 与 dummy 权重，保留量化配置。若后端不支持该配置会报错。文本前向不运行视觉塔，不验证生成精度。部分模型需要额外文件，例如 [DSV4.1 Flash 官方配置](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash/resolve/master/config.json) 的 Engram 需要同版本 tokenizer。examples/demo-dsv41/fetch-tokenizer.sh在联网环境执行一次，离线部署时将整个 `examples/demo-dsv41` 目录复制到容器。两张 Engram 表在此配置下约占 366 GiB 主机内存。配置和 tokenizer 无需下载权重。

模型目录和 `vllm serve` 两种入口共用 `EngineArgs.create_engine_config()` 的解析结果。ModelTrace 使用 vLLM 的 ModelConfig 校验词表、有效上下文长度和 MoE 能力，并从中取得层数、注意力头数、专家数和每个 token 的专家数。执行图统一输出 `model_config.num_experts` 和 `model_config.num_experts_per_tok`。例如 Mixtral 的 `num_local_experts` 由 vLLM 解析，无需在工作目录修改 config.json。此路径需要镜像中的 vLLM 提供 ModelArchitectureConfig 和相应的 ModelConfig 接口。


1. 用 EngineArgs 创建配置，NPUWorker 初始化单卡运行时，vLLM 注册表选择模型和原生 Forward。
2. 从 worker 读取 KV 规格及可用布局，按引擎的 layout、group、cache 规划流程为 KV 提供 2 GiB 预算。worker.initialize_from_config 初始化缓存和各组 MetadataBuilder。
3. 使用原生 KVCacheManager 分配块，构造一次 SchedulerOutput，按请求调度完整 prompt 或一个 decode token。NPUModelRunner.execute_model 生成设备输入、槽位和 Attention 元数据。kv_metadata.json 保存 Forward 中观察到的长度和槽位。捕获包括 Runner 准备阶段的设备工作，未执行历史 prefill，KV 内容不代表真实 prompt。
4. 自定义复合算子经 PyTorch dispatcher 调用。注册时为其原始实现添加观测范围，在内部重新启用 TorchDispatchMode，外层包装不重复计数。CANN profiler 采集设备任务。
5. 单进程物理 HCCL 初始化后，Runner 构造前注册逻辑组。TP 使用对称副本。启用 EP 时 ep=tp×dp，省略 dp 时由 ep/tp 推导。rank 为 DP 序号，ep_rank=rank×tp+tp_rank。EP 沿用 Ascend 的策略选择，仅模拟集合通信或 MC2 收发。门控和专家计算由上游执行。执行图中的 group_rows 来自实际 GMM group_list，底层缓冲区可能有未使用的行。
6. 在并行 JSON 中设置 `"enable_force_eplb":true` 将开关传入 Ascend additional_config。默认关闭。开启时框架以确定性轮转方式覆盖门控产生的专家编号，适用于负载均衡分析，无法验证精度。单次 token 副本少于专家数时仍有空专家。Trace View 标题和算子 Details 保留该开关。

### 跟踪时的内存与通信

调用 vLLM 参数解析器之前就开始观察复合算子注册，防止过早导入 Ascend 插件后丢失 MoE 内部调用。设备采集用弱引用跟踪存活中的张量和底层存储，分别分配单调递增的 ID。已释放的临时缓冲区不再跨层保留，后续复用地址的张量会获得新 ID。

DSV4.1 的 Decoder Replay 会用 CPU AllReduce 汇总各 DP rank 的压缩标志和 token 数。虚拟 DP 组在此处按对称副本复制本地列，仅处理按 rank 分列的调度数据。实际的裁剪决策、原生 Attention 元数据准备和模型计算仍由 Ascend 执行。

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
python3 -m model_trace.native --model examples/demo-qwen35 --parallel examples/tp2.json \
  --tokens 4 --context 129 --artifacts outputs/tp2-a --output outputs/tp2-a/trace_view.json
python3 -m model_trace.native --model examples/demo-qwen35 --parallel examples/tp2.json \
  --tokens 7 --context 129 --artifacts outputs/tp2-b --output outputs/tp2-b/trace_view.json
python3 -m examples.check_batch outputs/tp2-a outputs/tp2-b
python3 -m model_trace.native --model examples/demo-qwen35-moe --parallel examples/tp2-ep64.json \
  --tokens 4 --context 129 --artifacts outputs/moe --output outputs/moe/trace_view.json
op-model cases outputs/moe/execution_graph.json --version 2 -o outputs/moe/cases.json
python3 -m examples.check_runner outputs/moe
```

- 首轮在混合缓存的块大小选择处失败。入口现已按原生执行器顺序，在加载模型后调用平台的 update_block_size_for_backend。对具有 non_spec_state_indices_tensor 的循环状态，导出实际状态索引和 Runner 批次中的逻辑序列长度，不构造分页 KV 表。全注意力保留原生分页元数据。
- 模块发现以重复容器、子模块编号、深度和文本分支为依据。结合类名、模块路径和调用范围推导语义。新模型若含多个同等候选，入口会明确报错。仅验证了当前镜像的原生文本解码，未覆盖任意远程模型实现。
- 在单卡 worker 初始化后临时注册 TP 和专家 TP 组，以对称副本模拟 AllReduce、AllGather 和 ReduceScatter。TP2 与 EP64 对应 DP32，专家按原生 EP 组分片。此处不模拟真实多机拓扑和通信带宽。进程退出前恢复原生组。
- 单次采集按张量身份、存储视图、写目标和 Triton 参数传递批量轴，并保留已有算子规则。对融合调用的轴继承属于推断。仅有 Triton 参数时，Details 中的 triton_operands 不区分读写。未知或数据依赖维度可能保留采集值。第二次不同批量仅用于验证，运行时生成图无需两次采集。

## 分阶段采集与调用栈

原生入口默认在 Chrome Trace 的算子 Details 展示 python_stack，按调用位置到入口的顺序记录文件、行号和函数。stack_source 为 dispatcher 或 triton，关联不到时显示 unavailable。一个 Python 调用可能启动多个设备任务，这些任务可以共享同一条栈。栈中不包含 C++ 内部函数或局部变量。execution_graph.json 中节点的 python_stack_id 引用顶层 python_stacks 表。分发 trace 前请检查栈中的本地路径。

以下示例均使用 Qwen3.5-35B-A3B 的原生 decode、dummy 权重和虚拟 EP64。

```sh
python -m model_trace.native --model examples/demo-qwen35-moe --parallel examples/pp2-first.json --pp-output stage.safetensors --artifacts stage0 --output stage0.json
python -m model_trace.native --model examples/demo-qwen35-moe --parallel examples/pp2-last.json --pp-input stage.safetensors --artifacts stage1 --output stage1.json
python -m model_trace.trace_view stage0 stage1 --output trace_view.json
```

- PP 使用 vLLM 的 get_pp_indices 选择连续层。两次采集分别覆盖第 0–19 和 20–39 层，以文件传递 hidden_states 和 residual。后续阶段必须传入上游文件。各阶段步号从零开始。
- SP 用 examples/sp2.json 开启原生 FlashComm1。要求 sp 等于 tp，pp 为 1，bs 能被 sp 整除。TP2、DP32、EP64、bs=4 时本地 2 行，EP 聚合到 128 行，top-k=8 的路由缓冲区为 1024 行。本 rank 的四个专家各处理 4 行。

可对每个采集目录执行 `op-model cases execution_graph.json -o cases.json`，随后在仓库根目录运行 `python -m examples.check_runner 采集目录`。检查覆盖调用引用、KV 长度、分层和轨道对齐。needs_adapter 表示仍需单算子执行适配。

### Triton 间接访问

开启 `--artifacts` 后，执行图中的 `op_context.ttir` 给出静态访存信息，`op_context.relocation` 记录从指针表到张量视图或已注册主机映射的关系。独立回放还需要 `--capture-controls`。支持范围、验收步骤和资源要求见[指针重定位](control-replay.md#指针重定位)。


### 逐调用校验设备 Shape

Operator 详情保留调用参数和张量元数据。Kernel 详情从同次采集的
`kernel_details.csv` 按物理流、任务 ID、开始时间和名称关联，空缺字段保留为空。
模拟通信按一次逻辑调用占一格，展开的本地任务见 `simulation_kernels`。
独立回放使用 OP-Model 的 `replay --device npu --verify-device`，保留
`profile_device.csv` 和 `replay.json`。生成 cases.json 后重新导出即可看到 case_id。

```bash
python -m model_trace.trace_view capture --output capture/trace_view.json
python -m examples.check_kernel_shapes capture audit/off
```

使用同一场景的关闭采集基线。先验证全局计算任务与可见 Shape，再逐调用比较回放。
`kernel_comparison.json` 将 DMA、字段不完整、序列差异和 Shape 差异分开统计。
存在 partial 时仅可确认已导出的维度。独立用例会去重，报告按原始调用展开。

### 按峰值并发显示 Kernel

原生采集默认把同一次 Forward 的执行流与理想数据流写入 `--output`。加 `--compact` 选择紧凑版，`--streams` 单独导出实测多流。使用
`--artifacts` 会同时保留 `trace_view.json`、`trace_compact.json`、`trace_streams.json` 和
`device_graph.json`。并发图保留 Layers、Modules、Operators 三行，下面的
Kernel 行数等于实测峰值。物理流编号在 Details 中。图上只排列设备计算任务，
不显示 DMA、事件或等待。标有 [sim] 的格子是为模拟通信而实际执行的本地计算。

同一行可复用给不同的物理流。按设备开始时间分配最先可用的行，结束时刻恰好
等于下一任务开始时刻视为不重叠。删除空闲区间，合并能共用一列的任务，
仅在一个任务与多个先后执行的任务重叠时延展宽度。并行的不同上层调用用 ∥ 分隔。
横轴只表达重叠关系，不能由宽度换算耗时或推断跨流同步。

```bash
python -m model_trace.trace_view prefill/on decode/on --streams --output trace_streams.json
python -m model_trace.trace_view prefill/on decode/on --output trace_view.json
```

日常采集无需基线，Device Graph 的 timing_source 为 capture。为避免采集控制张量对下发节奏的影响，只在需要 OP-Model 回放时启用 `--capture-controls`。该选项会保存可能包含输入 ID 的张量。采集器按存储、视图和最近写入复用只读控制快照。推理张量缺少版本计数器，写入追踪依赖算子 schema 和 Triton IR。框架外的未声明写入可能无法识别。

```bash
python -m model_trace.native --serve-file examples/dsv41-ep64.serve \
  --phase prefill --rank 3 --batch-size 4 --capture-controls \
  --artifacts prefill/on --output prefill/concurrent.json
python -m op_model cases --version 2 prefill/on/execution_graph.json -o prefill/on/cases.json
python -m model_trace.trace_view prefill/on --streams --output prefill/on/trace_streams.json
```

生成用例后可离线刷新 `prefill/on/trace_streams.json` 来显示 case_id。
`python -m examples.check_concurrency prefill/on prefill/off` 分别验证视图相对本次采集的重叠关系、采集相对独立基线的差异。两次执行的重叠集合可能有差别。检查阶段不会修改采集时间戳。省略第二个路径只验证本次采集。

仅需另做基线排布时，在 OP-Model 生成 cases.json 之前执行
`python -m model_trace.device_graph prefill/on --baseline prefill/off`。
逐流核对名称、类型、顺序和可见 Shape 后才使用基线起止时间。再次导出并发图，
由 OP-Model v2 生成的 device_schedule 将每个设备任务映射到调用和 case_id。
运行 `python -m examples.check_concurrency prefill/on prefill/off` 对比每一对重叠任务。
单算子独立回放只验证调用内部设备任务，不重建整网并发。

### 沿数据流查看上下游

使用已有采集目录离线生成，无需再次 Forward。

```bash
python -m model_trace.trace_view prefill/on decode/on --streams --flows --output trace_flows.json
python -m model_trace.trace_view prefill/on decode/on --streams --flows --output dataflow.html
python -m model_trace.trace_view prefill/on --streams --focus op1167 --output local.json
```

在 HTML 里搜索调用 ID，点击上游或下游继续追踪。JSON 中的 `DataFlow` 通过
Chrome Flow Event 表示。每对调用一条箭头，起点在生产调用最后一个可见设备格，
终点在消费调用第一个可见格。它表达调用之间的依赖，不确定具体由哪个内部
Kernel 读写。重叠导致箭头无法正向排列时，保留 Details 中的 producers 和
consumers，另记在 dataflow 的 unplaced 中。JSON 使用 `--focus` 时只画与指定调用
直接相连的边。HTML 使用该选项时以指定调用作为初始焦点。

追踪依据为输入来源、已记录的共享存储写入和 Triton 读集合。跨过没有设备格的
中间调用时保留路径证据。共享存储的不同切片可能导致保守关联。未连线不能证明
可安全并行，仍需核查写后读以外的冲突、未声明副作用、同步和资源限制。

### 放大 Kernel 数据流

在保留执行图的采集目录上运行以下命令。浏览器版可调行距和格宽，点击 Kernel 聚焦上下游。青色代表跨显示行，橙色代表同行。显示行按并发位置排列，物理流以 S 编号为准。箭头表示算子间的张量依赖，格宽不表示耗时。

```sh
python -m model_trace.trace_view prefill/on decode/on --timeline --output flow_timeline.html
python -m model_trace.trace_view prefill/on decode/on --streams --flows --kernel-gap 4 --output trace_flows_wide.json
```

JSON 默认在相邻 Kernel 行之间插入 4 行留白，每行有一个仅供显示的 Layout 标记。统计时排除这些标记。查看器可能折叠留白，使用 `--kernel-gap 0` 可恢复紧凑布局。

### 理想算子依赖图

```sh
python -m model_trace.trace_view prefill/on decode/on --ideal full --output trace_view.json
python -m model_trace.trace_view prefill/on decode/on --ideal layers --output layers.json
```

每次有设备计算记录的算子调用占一格。以捕获的张量依赖为准，假设所有算子等耗时、资源无限，按最早可执行步排布。同一行连续格之间有直接依赖，空格后可复用该行，箭头表示分支、汇合等全部可见依赖。横轴每 10 个单位为一步。详情保留输入 Shape、原始物理流和 Kernel 列表。

full 保留全图依赖。layers 将各层独立排布，假设外部输入已就绪，跨层关系保存在 external_inputs 和 external_consumers。没有可见上游的调用都从第零步开始。图中没有加入原始流顺序、设备资源冲突或额外同步约束，不能据此断定可安全并发或推算耗时。

### 对照实测和理想并行

```sh
python -m model_trace.trace_view prefill/on decode/on --ideal compare --output trace_view.json
```

顶层分为可独立折叠的「01 实际执行流 · Actual」和「02 理想数据流 · Ideal」。多组采集按输入目录顺序横向排列，Phase 和 Layers 行在两组中上下对齐。横轴仅在层边界对齐，宽度不表示耗时。理想图的 Operators 行直接复用实际 Operators 行的名称、符号 Shape、实测 Shape 和 Python 栈。同一调用的多个 Kernel 合并为一格，可通过 graph_node 对照，点击可查看 Shape、物理流、Kernel 列表和直接上下游。Ideal 只使用张量依赖，层外输入视为已就绪。上下两部分均保留数据流箭头。完整原生采集离线导出 JSON 时默认采用此布局，缺少执行图或设备记录的旧采集保留紧凑视图。

### 点击联动

```sh
python -m model_trace.trace_view prefill/on decode/on --linked --output trace_view.html
python -m model_trace.trace_view prefill/on decode/on --linked --output trace_view.json
```

离线 HTML 支持点击实际算子或 Kernel，按采集序号和 graph_node 高亮理想图中的当前调用、直接上游和直接下游。跨层调用可从详情跳转。理想图只显示编号层时，层外调用只能在实际图中查看。

两组各自保留 DataFlow 数据依赖，组间不连线。HTML 点击后只绘制当前层内选中调用的直接入边和出边。实际侧箭头落在 Kernel，理想侧箭头落在 Operator。`--linked` 导出 JSON 时，两边的 Operator 同时显示可搜索的编号，例如 `1/op1874` 表示第一组采集的 op1874。

需要跨组定位时，用 `python -m model_trace.trace_view prefill/on decode/on --match-line --output trace_view.json`。每次理想 Operator 调用仅有一条 OperatorMatch 线指向对应的实际调用。实际调用被分段时优先定位独占格，其次选并发数最少的最早片段。箭头按显示时间排序，仅用于定位。两侧 DataFlow 仍各自表示张量依赖。

### A5 上单卡采集 DSV4.1 Flash POD W4A4 Prefill

需要支持 POD 的 vLLM Ascend 分支、匹配的 DeepGEMM 与 deep_gemm_pod，以及带有量化配置和 Engram tokenizer 的模型目录。将 [启动参数](../examples/dsv41-a5-pod.serve) 中的 `examples/demo-dsv41` 替换成该目录。可使用只含配置和 tokenizer 的副本。ModelTrace 解析参数后强制使用 dummy 加载器。

```bash
ASCEND_RT_VISIBLE_DEVICES=0 ASCEND_VISIBLE_DEVICES=0 python3 -m model_trace.native \
  --serve-file examples/dsv41-a5-pod.serve --rank 0 --phase prefill \
  --batch-size 4 --prompt-len 128 --artifacts outputs/a5-pod \
  --output outputs/a5-pod/trace_view.json
```

仅支持 TP1、逻辑 DP8/EP8 的 rank 0 和吞吐模式。关闭投机解码、EPLB 和 KV 传输后，原生服务选择器要求的生产者角色和冗余专家均不存在。采集期间 ModelTrace 直接选择 deep_gemm_pod，在单 rank HCCL 组上创建 48 个本地专家的 FP4×FP4 缓冲区。路由结果对 48 取余，可能把多个专家映射到同一个本地专家。Engram 以零值 dummy 行和单位缩放模拟 EDP 响应，再调用原生 MXFP8 staging。模拟部分会产生额外设备操作。此图用于核对单卡算子路径，不能代表生产 EP8 的负载、跨卡通信和延迟。

### 从未关联的设备任务发现原生 Python 入口

在同一版本的可信环境下，先在原采集命令加 `--discover-native --artifacts outputs/discovery`，再按以下步骤处理。

1. 执行 `python3 -m model_trace.vendor outputs/discovery`。按真实发射范围选择最内层公开模块函数，输出 `native_plan.json`。入口来自 vLLM Ascend、ops、TileKernels 和 DeepGEMM。此过程只观察当前线程。
2. 再用相同模型和场景运行一次，去掉 `--discover-native`，加 `--native-plan outputs/discovery/native_plan.json --artifacts outputs/native`。默认只捕获张量规格。仅在需要字节对比时显式加 `--snapshot-native`，此时保存输入、返回值和变更后的张量，按 SHA-256 去重。每份 native_blobs 文件为 zlib 压缩的逻辑张量字节。仅在可信、可保存输入的离线环境启用，留足磁盘空间。快照会同步设备，不能用该次结果评估性能。
3. 在可同时导入 OP-Model 和 ModelTrace 的相同镜像中运行以下命令。回放需要原供应商 Python 包、原生库和编译环境，使用独立进程，无需加载模型或初始化多卡进程组。

```bash
python3 -m op_model cases outputs/native/execution_graph.json -o outputs/native/cases.json
python3 -m op_model replay outputs/native --native-only --verify-device --synthetic
python3 -m model_trace.native_check outputs/native
```

`--synthetic` 从规格生成输入，无法从 Shape 安全生成的控制值会报告 `needs_control`。若使用了 `--snapshot-native`，去掉 `--synthetic` 以进行字节对比。

图中 native 节点是实际的 Python 调用边界。记录各形参绑定、张量视图和存储别名。保守地把所有张量实参视作可能读取，仅在显式启用快照时比较调用前后的逻辑字节来识别可观测写入，另跟踪返回张量。无法由这种方式证明同值写回、内核内部指针读写、隐式全局状态或每个工作区的访问范围。一个入口可能发射多个 Kernel，核对时要检查实测序列。若设备 CSV 没有 Shape，需单独查看调用层张量元数据。不要将回放成功等同于输出逐字节一致。
