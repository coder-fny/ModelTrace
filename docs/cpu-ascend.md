# DSV4.1 Flash 的 CPU 算子核对

实验入口适用于带 DeepSeek V4.1、POD 和 bounded replay 的 vLLM Ascend 源码。需 CPU PyTorch、C++20 编译器、完整的 vLLM Ascend 仓库和 torch_npu 包源码目录。仅传入可信的本地源码，工具会加载 Python 并编译 C++。各命令使用单独的 Python 进程，避免重复注册 dispatcher。

## 独立 Decoder 探针

```bash
python -m model_trace.cpu_decoder --config "$CONFIG" --serve "$SERVE" \
  --ascend "$ASCEND_REPO" --npu "$TORCH_NPU_DIR" --output cpu/trace_view.json
python -m model_trace.operator_alignment a5/trace_view.json cpu/trace_view.json cpu/comparison.json
```

场景限定为单请求 8192 tokens、TP1、逻辑 DP8/EP8、rank 0、BF16、启用 POD W4A4 与 mHC 交接的 eager Prefill。仅解析所需开关。模型配置和启动文件用于构造输入，无需导入历史 trace。通过 AST 单独加载模型中的 DecoderLayer、MoE 交接方法、Attention 入口、重放逻辑和 Fake 函数。使用 Meta 张量和简化的模块初始化，模拟 A5 能力和已配置的 MoE 后端。没有运行 NPUWorker、完整 ModelRunner、Engram 计算或实际 POD 内核。Attention 的原生 Fake 只声明原地写入，不展开内部算子。没有设备时间或 Kernel。

对比文件保留两侧逐项记录，索引从零开始。strict 检查原位置的名称、张量签名和直接依赖。另按层、名称、输入输出 Shape 和 dtype 求最长公共子序列，允许缺项并保持顺序。重复签名可能有多种配对。直接依赖只比较已配对调用的上游位置，不消除视图或中间调用。

## 使用已有 A5 输入单独核对 Meta

```bash
python -m model_trace.meta_audit --graph a5/execution_graph.json --reference a5/trace_view.json \
  --ascend "$ASCEND_REPO" --npu "$TORCH_NPU_DIR" --output cpu/meta_audit.json
```

从单次采集的 graph 恢复每次调用的输入形状、步幅和参数。用 PyTorch Meta、Ascend Fake 或去除外部计算调用后的原生分配逻辑检查返回 Shape 和 dtype。预分配缓冲区、无返回值和不支持的算子分别统计。该检查依赖原始调用清单，不能用来证明独立捕获的覆盖率、依赖、写入内容、数值或性能。未提供实现时保留缺项。不同源码版本的函数和 schema 可能不兼容。
