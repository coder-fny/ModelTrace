# 参与开发

请从 [README](README.md) 的快速开始建立环境。提交前执行以下命令。

```bash
python -m unittest discover -s tests -v
git diff --check
```

- 修改路由、指标或时间线时，在 tests/test_analysis.py 中加入直接测试。
- 修改自动适配时，覆盖成功、拒绝、重放和上下文退出后的行为。
- 测试使用代码生成的小型合成数据。请勿提交实机采集、调用栈、性能库、权重或内部环境配置。
- 新报告放在 outputs/。提交前检查差异，避免包含权重、环境文件、本机路径和原始诊断日志。

## 本地验证

```bash
python -m pip install -e '.[test]'
python -m unittest discover -s tests -v
python -m examples.capture
```

修改资源或打包配置时，运行 `python -m pip install build` 和 `python -m build`，在仓库以外的新环境中安装生成的 wheel，执行 `model-trace demo --output demo` 并确认只生成 `demo/trace_view.json` 和 `demo/execution_graph.json`。新增公开文档或示例时，同步更新 `MANIFEST.in` 中的文件清单。CI 同时检查离线示例与 CPU 测试，设备功能请额外说明硬件、软件栈、请求形状和模拟范围。

提交 Issue 或 PR 前请清理真实启动参数中的敏感路径、网络地址、模型数据及访问凭据。控制张量、调用栈和 Profiling 可能含业务数据，优先使用最小合成样例。
