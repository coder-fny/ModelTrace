# 参与开发

请从 [README](README.md) 的快速开始建立环境。提交前执行以下命令。

```bash
python -m unittest discover -s tests -v
git diff --check
```

- 修改路由、指标或时间线时，在 tests/test_analysis.py 中加入直接测试。
- 修改自动适配时，覆盖成功、拒绝、重放和上下文退出后的行为。
- tests/fixtures 保存历史回归样例。部分诊断已移除机器路径和堆栈。更新时记录模型、运行参数、框架版本及预期变化。
- 新报告放在 outputs/。提交前检查差异，避免包含权重、环境文件、本机路径和原始诊断日志。
