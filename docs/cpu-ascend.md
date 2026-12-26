# CPU Forward 与 Meta 核对

## 从模型目录执行

在已安装兼容 CPU vLLM 的环境中运行。模型配置和阶段由命令指定。

```bash
model-trace --model "$MODEL" --phase prefill --tokens 128 --output outputs/prefill
model-trace --model "$MODEL" --phase decode --tokens 4 --context 128 --output outputs/decode
```

Prefill 输入一条连续序列，Decode 输入四条单步请求。CPU 侧执行 vLLM 模型的 FakeTensor Forward，只提供输入 ID 和位置，不构造 Ascend 的 KV Cache 或 Attention Metadata。需要设备上下文、真实张量值或缺少 Fake 实现的路径可能阻塞。失败时查看终端中的阻塞阶段，成功时执行图的 `coverage` 提供覆盖情况。成功时可打开 `trace_view.json` 查看调用和依赖。

## 复用已注册的实现

CPU Forward 和下方的逐调用核对都可以传入可重复的 `--meta-library /path/to/library.so` 和 `--meta-module package.module`。先加载动态库，再导入 Python 注册模块。仅使用可信且能在当前 CPU 环境加载的原生扩展。避免导入会初始化设备的包。未指定时使用当前进程中已注册的算子。

## 使用已有执行图逐调用核对

```bash
python -m model_trace.meta_audit --graph "$RUN/execution_graph.json" \
  --reference "$RUN/trace_view.json" --output outputs/meta_audit.json
```

工具按原调用的输入 Shape、步幅、dtype 和参数创建 Meta 张量，匹配精确的 dispatcher 重载并比较返回 Shape 和 dtype。无返回值单独记录。没有对应实现的 Python 入口和 Triton 启动会标为 unsupported。该检查依赖已有输入，不能证明独立 Forward 完整、数值一致或设备性能相同。

若已有相同场景的独立 CPU 和设备时间线，可以用以下命令比较顺序、张量签名与直接依赖。

```bash
python -m model_trace.operator_alignment "$RUN/trace_view.json" outputs/prefill/trace_view.json outputs/alignment.json
```
