# 控制张量采集与单算子回放

## 两个文件的标准接口

仅在回放需要控制值时，使用 `python -m model_trace.native --capture-controls`。控制张量可能包含 token ID，请限制访问。默认采集不导出这些内容。以下命令在两个独立的目录中运行采集与回放。

```bash
python -m model_trace.native --model examples/demo-qwen2 --parallel examples/single.json --capture-controls --output outputs/capture
mkdir -p outputs/replay
graph=outputs/capture/execution_graph.json
op-model cases "$graph" --version 2 -o outputs/replay/cases.json
op-model replay outputs/replay --device npu --control-graph "$graph"
```

NPU 参数张量还记录物理格式编号 `npu_format`。量化权重可能具有相同的 Shape 和 stride，但存储格式不同，OP-Model 回放前按记录恢复权重布局。这个字段只包含格式信息。

控制值随执行图的 `tensor_values` 保存。OP-Model 会核对图和用例的标识。使用 `--synthetic` 时无需控制值，无法可靠生成的输入会单独标记。

## 低层调试与历史分文件回放

准备 [DSV4.1 Flash 示例](ascend.md#dsv41-flash-ep64) 的模型配置和 tokenizer。下例从 ModelTrace 的仓库根目录执行，假设已经安装 OP-Model 命令行工具。每轮使用新目录。

```bash
export OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 ASCEND_RT_VISIBLE_DEVICES=0
for phase in prefill decode; do
  d=outputs/dsv41-controls-ep64/$phase
  python3 -m model_trace.native --serve-file examples/dsv41-ep64.serve \
    --rank 3 --batch-size 4 --phase "$phase" --capture-controls \
    --artifacts "$d" --output "$d/trace_view.json" || exit 1
  op-model cases "$d/execution_graph.json" --version 2 -o "$d/cases.json" || exit 1
  python3 -m examples.check_runner "$d" || exit 1
  op-model replay "$d" --device npu || exit 1
  python3 -m examples.check_replay "$d" || exit 1
done
```

也可以在不同机器上分步执行。OP-Model 生成用例仅读取 `execution_graph.json`。A2 独立执行只需同一轮的 `cases.json`、`tensor_values.json` 和 `replay.py`，另需原采集镜像的 torch、torch-npu 和 vLLM Ascend 算子注册环境。无需启动模型、请求调度或通信组。用 `--op npu.npu_grouped_matmul.default` 选择算子，或用 `--case-id` 选择一个用例。筛选结果写入 `replay_selected.json`。

## 采集语义

- 默认不采集数值。开启 `--capture-controls` 时，在 dispatcher 调用之前快照 int16、int32、int64、bool 输入及部分按参数名识别的 8 位掩码、索引和元数据。纯视图操作跳过，后续读取时再快照。排除纯 out 参数。原地操作保存写入前的值。
- 单张量上限 4 MiB，累计快照上限 512 MiB。超限或非 strided 输入标为 `control_skipped`，对应的 v2 用例标缺。快照复制在原始 profiler 中有单独的 MTControl 范围，按 Flow ID 从展示中移除。
- 输入边记录 device_type 和 control_id。tensor_values.json 按逻辑连续字节的 SHA-256 去重，使用 zlib 压缩和 Base64 编码。Shape、dtype、stride、偏移及共享存储关系在图中保存。OP-Model 将设备和控制张量摘要写入 spec.context，参与去重。相同 Shape 的不同路由或 Block Table 可能生成不同用例。
- 控制输入可能包含 token ID、索引或工作区中的数据。只在受信环境内采集和回放，按原始输入的敏感级别管理。跨版本、跨硬件的私有算子元数据不能保证兼容。

## 如何理解验证结果

`replay.json` 记录每个用例的执行结果。浮点权重及普通激活使用按 case_id 设种子的合成输入，普通 INT8 数据置零。恢复控制值和视图后按原 overload 调用 torch.ops，并执行 NPU 同步。检查返回张量的 Shape、dtype、返回数量及写入目标的张量规格。通过不代表数值一致、实际发生了写入或特定 Kernel 耗时。单次调用也不保证单独发射一个设备任务。

`coverage.json` 用单阶段紧凑视图的 graph_node 或 dispatch_id 关联原图节点和去重用例。`linked_cases` 按不同 case_id 计数，`device_steps` 按展示格数计数。无 dispatch_id 的任务记为 unlinked。模拟通信只记 proxy。纯视图、主机操作等仍保留在全量用例中，不能计入设备算子通过率。

改变并行配置时，原控制值和关联关系仅适用于原始输入。只有能确认算子路径、切分轴、补齐和路由规则的部分才能推导新规格。需要实测性能库或校准模型才能从规格进一步估算耗时。

## Triton 启动与独立回放

ModelTrace 在 JITFunction.run 边界记录实际启动。warmup 编译不生成算子。每个节点有独立的 launch_id、Python 栈、模块范围、参数顺序、动态参数、constexpr、Grid、显式编译选项与 JIT 源码摘要。图中 op 使用 triton 加完整模块路径。Trace View 的 Details 通过 graph_node 和 launch_id 回查节点。原生 dispatcher 的 ID 保留原有编号。

Triton JIT 调用通过写入传入张量产生结果。call.returns 为 null，call.writes 指向可能被写入的输入边。在同一次启动返回时读取 compiled.asm["ttir"]，按实际编译变体解析 tt.load、tt.store 和原子操作。沿 SSA 回溯地址操作数，区分基址与偏移、掩码和数据。call.reads 与 call.writes 表示静态可能访问的边，掩码和分支会影响实际访问。通过底层存储关联后续读取和跨视图依赖。普通与多表模式使用不同的 schema_ref。Block Table 在图中展开为真实目标张量，回放时根据新的内存分配生成指针数组。不会直接回放旧指针。遇到缺失 IR、未能解析的访存基址、未绑定的间接目标时会记录 missing。外部 Engram UVA 以 external_reads 标明。

使用 --artifacts 时，triton_ir.json 按 SHA-256 保存 TTIR 文本。execution_graph.json 中 op_context.ttir.accesses 记录指令行号、形参、解引用深度和访问模式。depth=0 表示直接访问，depth=1 表示对地址表中的目标访问。表内各个张量均视为可能目标。当前分析面向 Ascend 输出的单函数内联 TTIR 文本，不能覆盖任意 MLIR 方言、复杂控制流中的指针合流或任意外部内存分配器。

在原来的 A2 镜像中，使用开启 --capture-controls 的采集产物生成 v2 用例。下面的回放命令只读取阶段目录内的 cases.json 和 tensor_values.json。

```bash
op-model replay "$d" --device npu --triton-only --verify-triton
```

从本地安装的 vLLM 和 vLLM Ascend 包发现 JIT 入口，校验参数名与源码摘要。请使用可信的用例和相同的 vLLM Ascend 环境。--verify-triton 要求每个已执行用例的同步区间恰好存在一条同名设备记录，输出 replay_triton.json 和 profile_triton.json。按 --case-id 筛选时使用 replay_selected.json 和 profile_selected.json。

**资源要求**　DSV4.1 Flash 的 BF16 用例需要约 184 GiB 可注册主机内存。回放进程按容量复用只读映射，分配时清零整个区域。浮点权重和激活仍为占位值，设备启动证据和写入目标规格不验证数值正确性或性能。

### 指针重定位

在创建 Worker 前进入跟踪范围。遇到 Tensor.data_ptr() 时采用弱引用记录已发布的张量。通过 ctypes 观察 CANN 的主机注册、获取设备地址与注销。torch.tensor 从整数列表构造一维 int64 或 uint64 表时，逐项匹配已发布的张量地址或已注册映射的内部地址。采集结束后检查使用过的表是否仍与构造时一致，发现变化会终止导出。

- op_context.relocation.tables 按形参保留槽位顺序。每个设备槽位有 target、offset 和 size。target 是该参数附带的张量列表中的索引，offset 是相对于 Storage 的字节偏移。共享 Storage 的张量保留别名关系。
- 主机槽位引用 regions 中的局部编号和字节偏移。regions 保存注册类型、逻辑字节数和标志位。捕获的指针表跳过控制张量导出。
- OP-Model 校验 TTIR 间接访问集合，重建张量和 CANN 只读映射，再生成新地址表。replay_triton.json 的 relocated_slots 记录重建的地址数量，mapped_bytes 记录逻辑映射大小。同一映射可能跨用例复用。
- 仅支持已跟踪的静态表和一层间接寻址。设备内动态生成的表、未发布地址的原生分配器、嵌套指针与可写主机映射需要进一步支持。未解析的间接目标会标记缺项或拒绝回放。旧版缺少 TTIR 或重定位信息的用例需重新采集。

### 复合算子展开和设备回放验收

在插件加载前观察 torch.library.Library.impl 注册的 vLLM 和 vLLM Ascend PrivateUse1 Python 实现。执行时重新进入同一 DispatchRecorder，保留内部 dispatcher 调用和 Triton 启动。模拟通信保留原有边界。execution_graph.json 的 composites 记录父级和直接子节点，输入输出仍由实际子调用的张量依赖描述。Trace View 的 composite_path 展示嵌套路径。未经过这个注册入口的 C++ 融合实现保留为原生叶子。无法观察内部调用的范围可能没有子节点。

使用可信输入和匹配的运行环境。生成 v2 用例后执行以下验收命令。

```bash
op-model replay "$d" --device npu --verify-device
python3 -m examples.check_replay "$d"
python3 -m examples.check_discovery "$d"
```

OP-Model 在本地 dispatcher 中解析精确重载并检查采集到的 schema。JIT 入口来自已安装包，验证实现类型、源码和编译产物。CPU 锁页属性和已观测的底层连续张量形状用于恢复传输和切片路径。discovery.json 按原始图调用逐一比较设备 Kernel 名称及次序。其他设备、结构操作、无可关联设备任务和通信代理单独记录。对比只覆盖当前执行路径，不能证明内容数值、设备耗时或其他编译变体一致。

## 大尺寸控制输入与整数数据

`--capture-controls` 默认限制单个控制张量 4 MiB，每次采集 512 MiB。可按实际请求增大 `--control-limit-mib` 和 `--control-budget-mib`，例如分别指定 128 和 2048。这些值约束未压缩的控制输入快照，保存前请预留设备内存。超限时仍记录缺失原因。控制图只应在可信环境中使用。

调度器依据注册参数和调用 Schema 为 int32 权重以及带权重尺度和激活尺度的 int32 累加结果记录 `data_role`。这些数据由 OP-Model 重建。索引、路由和位置张量没有该标记，仍需受约束的值。对 Triton 特化，若 TTIR 证明某个输入仅写入且没有被读取的同存储别名，采集结束前丢弃该输入的临时副本。不能由此推断输出 Shape 一定出现在 CANN CSV 中。

完成带 `--verify-device` 的 NPU 回放后，可用 `op-model align execution_graph.json /path/to/replay -o alignment.json` 按原调用检查 Kernel 名称、顺序及 Shape。对使用 `--case-id` 或 `--op` 的筛选回放追加 `--selected`。

## Kernel 输入输出的证据来源

`device_graph.nodes[].device` 始终保留原始设备记录。若可核验，`io.input`、`io.output` 提供按张量角色排列的 Shape，`io.evidence` 记录证据。Trace View 实际执行流的 Kernel 详情用 `inputs`、`outputs` 显示核验结果，`shape_source` 标注来源，`profiler_inputs` 和 `profiler_outputs` 供核对原始列。空列表 `[]` 表示零个输出，`null` 表示未知，`[""]` 表示一个标量。

- `cann_opp` 仅适用于缺少输出记录的设备任务。在采集机上读取实际 SoC 对应的 OPP 注册信息，核对输入 dtype 和格式。注册信息没有输出声明且全部二进制变体明确声明零输出时，记录空列表、变体数和配置文件摘要。遇到设备不明、配置冲突、缺少文件等情况保留未知。需要在配置好 `ASCEND_OPP_PATH` 的采集环境生成执行图。
- `triton_ttir` 根据编译特化的直接指针访问和本次启动的张量形状判断角色。读写参数同时出现在输入和输出中，未访问的参数仅保留在启动记录中。输出是写入目标的张量 Shape，不能据此推断有效写入元素数。间接写入、特化信息不全或一个启动对应多个 Kernel 时保留原始设备记录。
- `kernel_details.csv` 表示直接读取设备侧记录。即使读写角色与原始列不同，也不会修改底层 CSV、设备节点原始字段或事件时间。

使用 OP-Model 回放时让采集环境中的 `model_trace` 可导入。回放进程独立读取 OPP 声明，离线 `op-model align` 核验两侧证据。验收时分别查看原始 Shape 完整匹配数 `complete_shape_match` 和补充证据后的匹配数 `semantic_shape_match`。
