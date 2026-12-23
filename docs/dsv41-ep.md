# DSV4.1 Flash 单 Rank Decode 模拟

打开 TraceView.html，切换 Batch（1–256）、EP（8、16、32、64）、Rank 和层。点选算子查看输入、输出和不同 EP 的对照。CSV 导出当前配置的全部 40 层，共 804 个逻辑算子。方块等宽，只表示顺序，不表示执行耗时。切换参数时浏览器直接重算，无需重新采集。

## 如何看 Shape

假设 TP=1，DP=EP。B 是每个 Rank 的 Decode token 数，全局为 B×EP。384 个路由专家按专家编号对 EP 取余分配，每个 Rank 有 E=384/EP 个专家。模拟器为每个 token 循环选择 6 个专家，接收副本总数 R=6B。固定 B 切换 EP 时，权重第一维和各专家分组变化，GMM 的总行数保持不变。真实门控可能产生负载倾斜。

以 B=4、EP=64 为例，每个 Rank 的 6 个专家各接收 4 行。GMM Up 将 [24,5120] 映射到 [24,4608]，SwiGLU 输出 [24,2304]，GMM Down 输出 [24,5120]，Combine 后回到 [4,5120]。权重按逻辑线性层顺序展示。

## 从仓库根目录生成

只生成离线页面可运行以下命令。

```sh
python3 -m model_trace.dsv41_ep --output outputs/dsv41-ep64
```

在装有兼容 vLLM、torch_npu 的 A2 环境中可执行实机检查和代理图回放。

```sh
PYTHONPATH=. python3 examples/verify_dsv41_ep.py
python3 -m model_trace.dsv41_ep --output outputs/dsv41-ep64 --checks gmm_checks.json --replay
```

- gmm_checks.json 记录单卡 BF16 随机输入的分组矩阵乘、SwiGLU 与逐专家参考计算的数值对照，以及投影、Gate、TopK 的 Shape 检查。页面的 A2 标记只对应已验证的分组计算配置。
- sim_graph.json 和 sim_trace.json 来自 B=4、EP=64 的 vLLM 文本主干 FakeTensor 代理。回放核对 520 次投影及 MoE 调用的顺序和输出形状。FX 节点与页面逻辑算子的粒度不同。
- demo-dsv41/shape.json 按项目样例重建，未加载原始权重。稀疏注意力和 mHC 使用代理，未展开 KV 缓存、压缩和 Engram。Dispatch、Combine 为模拟，未运行 64 卡 HCCL。无法从此图推断实际融合方式、设备耗时或通信性能。

## A2 上的 40 层 Flash Decoder 局部回放

此入口与上文的离线代理独立。使用已安装的 vLLM 0.34 和 Ascend 插件环境，在项目根目录执行。40 层使用各自的随机 BF16 权重，需预留数十 GB 显存。默认只跑 1 层。

```bash
V=$(python3 -c 'import importlib.util as u; print(next(iter(u.find_spec("vllm_ascend").submodule_search_locations)))')
P="$V/_cann_ops_custom/vendors/custom_transformer"
export ASCEND_CUSTOM_OPP_PATH="$P" LD_LIBRARY_PATH="$P/op_api/lib:$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
python3 -m model_trace.flash_ascend --output outputs/flash40 --depth 40 --tokens 4 1 64
python3 -m model_trace.trace_view outputs/flash40/b{4,1,64} --output outputs/flash40/TraceView.html
op-model cases outputs/flash40/b4/execution_graph.json --version 2 -o outputs/flash40/b4/cases.json
```

- 直接调用镜像的 DeepseekV41DecoderLayer.forward，手动初始化所需组件。mHC Pre/Post、RMSNorm、Q/O 投影、Gate、TopK、GMM、SwiGLU 和共享专家在 A2 执行。输入为随机残差流，输出为 [B,4,5120]。参考检查比较同一局部模型开关采集时的输出，不能验证原模型精度。
- 使用仓库重建的 Flash 尺寸。Q 直接传给输出投影，未执行稀疏注意力、KV、压缩、Engram、Embedding 和输出头。Context 128 仅为位置参数。TopK 不驱动路由，采用本地输入重复 6 次和均值合并模拟 EP64 Rank 0，未进行跨卡通信。图中标注 partial_text_proxy。
- Trace View 只展示实际设备任务。Shape 取自同次采集的外层调用，TopK 等算子可对应多条设备任务。GMM 的 NPU 权重视图是 GKN，包含转置后的 stride。选择采集批量可切换实测基准，输入 Batch 可推导 1 到 64 的逻辑 Shape。EP 固定为 64。

## Ascend 原生稀疏注意力回放

在上节相同环境中增加 `--sparse`。默认 Context 129，要求奇数位置以完成 C2 的第二个 token。以下命令分别验证批量变化与真正的 TopK 截断。

```bash
python3 -m model_trace.flash_ascend --sparse --depth 40 --tokens 4 1 64 --output outputs/sparse
python3 -m model_trace.flash_ascend --sparse --depth 40 --tokens 1 --context 1153 --output outputs/long
python3 -m model_trace.trace_view outputs/sparse/b{4,1,64} outputs/long/b1 --output outputs/TraceView.html
op-model cases outputs/sparse/b4/execution_graph.json -o outputs/sparse/b4/cases.json
```

- 模型已能运行时可复用 DispatchRecorder、执行图 v1 和设备任务关联。未部署完整模型的单卡回放需要适配模型输入、并行边界和缓存规划。此入口沿用 Ascend Decoder 的 forward，手动组装投影和缓存，调用 AscendDSAV41Impl 的预处理、缓存更新和稀疏注意力方法，以及原生 Indexer 和 Compressor。为让 TorchDispatch 记录直接启动的 Triton 内核，flash_trace 封装了查询量化、索引排序和 C2 池化，保留原始实现及写入声明。
- 采用仓库的压缩序列，2 层 SWA、18 层 C2、20 层 C1。每层独立生成缓存和索引，未还原真实跨层共享与候选过滤。测试参数为滑窗 128、页长 128、Index 32 头 × 128 维、TopK 512、RoPE 64 维且基数 10000。使用合成历史 KV、随机权重与 C2 前序状态，按单步 Decode 准备设备元数据。未加载模型权重，未执行完整 Prefill、Engram 或真实 EP 通信。
- 每次采集前清零当前槽位，检查原始和压缩 KV、索引 K 与量化比例、C2 环形状态的实际更新。C2 环形页 0 保留。检查索引有序、去重、有效长度及填充，并与未开启采集的回放逐元素比对。图中只计设备计算与拷贝，去除 EVENT RECORD 和 EVENT WAIT。Shape 对应外层算子，可能有多个任务对应一次调用。
