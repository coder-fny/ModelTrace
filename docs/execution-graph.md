# OP-Model 联调说明

ModelTrace 的 FX 和 Ascend 原生导出使用整数 `graph_version=1`。OP-Model 通过文件生成 v2 用例。旧图没有版本字段，继续按历史格式读取。不要把 Profiler 时间线或设备视图当作执行图输入。

## 复现

从 ModelTrace 根目录运行。前两条使用安装了 PyTorch 的 ModelTrace 环境，最后一条使用已安装的 OP-Model CLI。两个项目无需相互导入。

```sh
python -m examples.op_model
python -m unittest tests.test_execution -v
op-model cases outputs/op-model/execution_graph.json --version 2 -o outputs/op-model/cases.json
```

[固定输入图](../tests/fixtures/runs/op-model/execution_graph.json) · [Forward](../examples/op_model.py) · [断言](../tests/test_execution.py)

| 场景 | 输入与操作 | 预期 |
|---|---|---|
| 0 | 独立连续 float32 矩阵 x、y，各 4×4，计算 x@y、x@y.T | 右矩阵 stride 为 [4,1]、[1,4]，共享 storage_id，tensor_id 不同 |
| 0 | add 的 alpha 分别为 2、3，另一次 slice 显式传 None | alpha 可区分，None 保留为 null |
| 0 | cat([x,x], dim=0) | 两条边引用同一张量。FX 已消除 dim，按 schema 默认值 0 读取 |
| 0 | x[1:,::2] | shape [3,2]、stride [4,2]、offset 4，与 x 共享存储 |
| 0 | 写入 z 前先取转置，add(out=z) 后读取转置 | writes 指向 edge 2，返回与 z 同 ID，sin 依赖写入者 |
| 0 | split(2) 后读取第二项，另取 max(dim=1) | 分别为 list、tuple，getitem 索引 1 对应 split 第二项 |
| 0、3 | 对两个副本执行 foreach 原地加法，另一个 Forward 人为移除 add 的输出元数据 | 前者写入两条边且 returns 为 null，后者 returns 为 unknown，missing 记录路径与原因 |
| 1、2 | [32,4] 输入与 [4,8,4] 权重的模拟 Grouped MM | GNK 权重，组行数 [8,8,8,8] 和 [32,0,0,0]，各 4 组、总计 32 行 |
| [历史图](../tests/fixtures/runs/qwen-ep/execution_graph.json) | 原有 4 个 Qwen EP 场景 | 报告可读，340 次调用缺少精确元数据 |

固定样例经 OP-Model v2 生成 25 个用例。两次相同的 clone 合并，4 个 Python getitem 缺少 dispatcher schema，另有 1 个故意缺失返回元数据的调用。这 5 项保留为 needs_metadata。needs_adapter 表示下游仍需提供执行适配。

## 数据约定

- 同一张图跨 run 共用 `schema_table`。每次调用的 `call.args`、`kwargs` 仅记录 FX 可见参数。默认值、关键字限制和别名声明见 schema。边编号从当前节点 inputs 的 0 开始，重复出现的输入保留各自的位置。
- `tensor_id`、`storage_id` 仅在单个 run 有效。stride 和 storage_offset 以元素为单位。非 strided 张量缺失项显式标记。旧 output 数组继续保留，容器类型和叶子路径由 call.returns 提供。
- 模块路径来自同一次 FX 调用的注解。可识别的 layers.N 记录零基层号。模拟 EP 的 group_rows 按本地专家排列，含空组。Dispatch 和 Combine 的 send、receive 按各自方向计数，包含本地副本。run.context 仍是上下文长度。
- FX 与原生采集分别使用 `make_fx.fake` 和 `torch_dispatch`，原生复现步骤见[昇腾联调](ascend.md)。权重和视图描述来自捕获路径，无法证明设备物理格式。缺失的 Attention 长度、布局、分页信息不做猜测，FakeTensor 不提供真实索引分布。模型代理使用 origin 区分，未将独立 Profiler 事件按序拼入 FX。
