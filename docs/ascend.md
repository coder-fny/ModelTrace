# A2 原生 Decode 与 Trace View

在已分配的 A2 容器中，从仓库根目录运行。已验证 Python 3.11、PyTorch 2.13.0+cpu、torch-npu 2.13.0.post1、vLLM 0.34.0 和 vLLM Ascend c105d408。依赖 Ascend 插件内部接口。使用独立进程，初始化单 rank HCCL 并占用可见设备 0。输出目录需为空。

```bash
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
for n in 4 1 64; do
  python3 -m model_trace.ascend --model demo-qwen2 --tokens "$n" --context 128 --output "outputs/a2-$n"
done
python3 -m model_trace.trace_view outputs/a2-4 outputs/a2-1 outputs/a2-64 --output outputs/TraceView.html
```

每个目录包含可离线打开的 trace_view.html、torch_npu Profiler 导出的原始 trace.json 和记录输入输出、参数与依赖的 dispatch.json。合并报告支持切换序列数、滚轮缩放、拖动、搜索、点击层名折叠以及从主机调用跳到设备任务。各次运行的时间原点独立。可在没有 torch 的机器上用上述最后一条命令重新生成 HTML。

## 验证范围

- 当前仅支持 demo-qwen2 尺寸的两层 Qwen2 文本主干、1 至 64 条序列、每序列解码一个 token。FP16 权重随机初始化，历史 KV 用零填充。无调度、采样、logits、权重加载或真实服务流量。
- 使用 vLLM Ascend 算子注册、DecodeOnly 元数据、块表和每层独立 KV。预热后清零缓存，捕获第二次真实 Forward。检查输出有限、形状和逐元素一致性，以及各层缓存有非零写入。此检查针对采集前后行为一致性。
- TorchDispatchMode 记录外层算子。参数按对象及存储追踪，依赖按直接来源和 Schema 声明的写操作保守推断。自定义算子内部和隐式 KV 依赖可能不会出现在依赖列表。记录器持有中间张量，增加显存用量。
- 原始设备任务按 async_npu 流标记与主机调用关联。主机调用耗时包含记录开销，异步设备任务可以延后启动。单次记录不适合作为稳态性能基准。CPU FakeTensor 入口及其静态时间线保持独立。
