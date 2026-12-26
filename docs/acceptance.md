# Ascend 设备算子一致性验收

标准 `model-trace run --verify` 将逐流验收和并发核对写入 `trace_view.json` 的 `verification` 与 `concurrency`。设备调度保存在 `execution_graph.json` 的 `device_graph`。如果基线与插桩逐流不一致，默认停止发布。以下命令适用于需要单独保留原始资料的开发调试。

在同一张卡、同一镜像内依次运行两个独立进程。每个进程只采一个阶段的一次原生前向。使用新的输出目录，在已准备好示例模型与 tokenizer 的仓库根目录执行。

```bash
export OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 ASCEND_RT_VISIBLE_DEVICES=0
for phase in prefill decode; do
  python3 -m model_trace.acceptance "outputs/audit/$phase" --run \
    --serve-file examples/dsv41-ep64.serve --rank 3 --batch-size 4 --phase "$phase" || exit 1
done
```

已有同一轮的 off 和 on 目录时，执行 `python3 -m model_trace.acceptance outputs/audit/decode` 离线重算。只需要 Python 标准库。单独采集一侧可用 `python3 -m model_trace.native --audit off` 或 `--audit on`，同时传入启动配置、阶段、输出和原始产物目录。

## 对照条件

两侧都保留配置、请求构造、占位权重、虚拟通信和 Ascend Profiler Level1。基线不安装复合算子注册钩子，不启用 DispatchRecorder、模块钩子或 Triton 标记。MC2 在基线通过 torch-npu 的两个收发入口接入同一虚拟传输实现。开启时按原生 dispatcher 捕获。工具核对配置、软件版本和实际 profiler 标记。两侧均关闭可选控制张量快照，防止它的额外拷贝干扰对比。这项验收无法验证真实多卡通信行为、推理精度、性能或开启快照时的原始开销。

## 判定规则

- 以 CANN 的 kernel_details.csv 为准，核对原始设备事件。按名称、核类型、OP Type 统计种类和次数。以设备开始时间排序，检查全局顺序及各物理流顺序。跨流交错变化会单独显示，全局顺序变化仍报错。DMA 单独核对名称、类型和顺序。同步与 Profiler 事件只做统计。
- 依据物理流、Kernel 标识与该流内的出现序号配对，比较 Input Shapes 和 Output Shapes。保留标量及可选参数的空位置。N/A 表示该侧没有可比的形状记录。一个算子可能产生多条设备任务，不能直接用 Python 调用 Shape 替换。Profiler 只暴露部分参数时，结论仅适用于已导出的字段。
- 用物理流、任务 ID、原始时间戳和名称关联设备记录。区分直接 Dispatch、同一 HostToDevice 流和 connection_id 下唯一来源的多任务关联、独立 Triton 启动以及完全未关联。不会按相邻时间猜测。Triton 启动能追溯 Python 栈，但不自动生成对应的 dispatcher 用例。
- acceptance.json 包含总体结果、差异区间、Shape 缺项、无 Dispatch ID 清单和未关联清单。kernels_off.json 和 kernels_on.json 逐项列出对照记录。序号从零开始，差异区间左闭右开。虚拟通信所触发的本地计算保留在原始对照中。
- failed 表示发现差异或归属缺失，进程返回非零。partial 表示已比较字段一致但部分 Shape 不可核验，传入 `--strict` 可将其作为失败。passed 表示检查均通过且无缺项。输出目录内包含原始 profiler 数据，需预留磁盘空间。
