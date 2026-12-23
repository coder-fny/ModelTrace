# A2 原生 Decode 与 Trace View

在已分配的 A2 容器中，从仓库根目录运行。已验证 Python 3.11、PyTorch 2.13.0+cpu、torch-npu 2.13.0.post1、vLLM 0.34.0 和 vLLM Ascend c105d408。依赖 Ascend 插件内部接口。使用独立进程，初始化单 rank HCCL 并占用可见设备 0。输出目录需为空。

```bash
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
python3 -m model_trace.ascend --model demo-qwen2 --tokens 4 --context 128 --output outputs/a2
```

打开 `outputs/a2/trace_view.html`。只需采集一次。默认显示 NPU 任务名和出现顺序，所有任务等宽，无时间间隙。点击任务可查看 Shape 公式和多个 Batch 的对照，输入 1 至 64 的整数可更新整张表，支持隐藏拷贝或导出 CSV。首尾 IN 和 OUT 为输入及输出阶段。

`device_trace.json` 供 Perfetto 查看，时间戳为任务序号。原始 `trace.json` 和 `dispatch.json` 仅用于重建和验证，保留原始记录。已有采集可离线运行 `python3 -m model_trace.trace_view outputs/a2 --output TraceView.html`，也可以传入多个目录切换基准。

本功能针对 demo-qwen2 的单步 Decode。逻辑输入取自与设备任务相关联的最内层算子。依据算子语义标记批量轴，权重、头数、头维和位置表保持不变。每条序列占用的 KV 页数由基准采集的块表确定，页数乘以 Batch 得到缓存首维。输出按算子规则推导，未识别的规则显示缺失。保留基准任务顺序，其他批量的拷贝任务和内核选择可能不同。物理内存格式、隐式工作区和耗时不在推导范围内。

## 验证范围

- 当前仅支持 demo-qwen2 尺寸的两层 Qwen2 文本主干、1 至 64 条序列、每序列解码一个 token。FP16 权重随机初始化，历史 KV 用零填充。无调度、采样、logits、权重加载或真实服务流量。
- 使用 vLLM Ascend 算子注册、DecodeOnly 元数据、块表和每层独立 KV。预热后清零缓存，捕获第二次真实 Forward。检查输出有限、形状和逐元素一致性，以及各层缓存有非零写入。此检查针对采集前后行为一致性。
- TorchDispatchMode 记录外层算子。参数按对象及存储追踪，依赖按直接来源和 Schema 声明的写操作保守推断。自定义算子内部和隐式 KV 依赖可能不会出现在依赖列表。记录器持有中间张量，增加显存用量。
- 原始设备任务按 async_npu 流标记与主机调用关联。主机调用耗时包含记录开销，异步设备任务可以延后启动。单次记录不适合作为稳态性能基准。CPU FakeTensor 入口及其静态时间线保持独立。
