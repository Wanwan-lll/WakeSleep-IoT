# WakeSleep-IoT 中文说明

本仓库公开边缘物联网重配置的实现、配置模板、数据生成脚本与测试。权重、适配器、教师经验、原始或派生数据、日志、论文草稿和实验结果均由使用者单独保管。

## 从哪里开始

- [核心方法](../core/)包括图前缀编码、边缘模型推理、教师反馈和 Sleep 更新。
- [三域模拟器](../iot_domains/)包含 O-RAN、边缘 MEC 与工业微电网的场景生成和动作校验。
- [实验 A 的方法表](../scripts/methods.py)列出 26 个正式配置。[结果导出脚本](../scripts/report_a.py)检查每个配置的 20 波记录，再核对分域、分跳和重连统计。
- [实验 B](../v17/)包含连续状态回放、连接条件、合成校准和可选 Kubernetes 测试。仿真与实机测量需要分开报告。

## 本地检查

在仓库根目录使用 Python 3.11 或 3.12 运行以下命令。前两项测试检查数据划分和连续控制。最后一条执行 36 步合成负载回放。这些检查不需要权重、GPU 或真实集群。

```bash
python -m pip install "PyYAML>=6,<7"
python -m unittest discover -s tests -p "test_a_full.py"
python -m unittest discover -s tests -p "test_v17.py"
python -m v17.launch --experiment a --mode full --plan
python -m v17.suite cpu --mode pilot --index 0
```

完整运行所需的原始文件、模型目录、四卡分配和输出路径见[复现实验说明](reproduction.md)。实验 A 在每个域的同一波次内检查 Wake 和评估提示词是否重叠。实验 B 的正式配置需要设置 `WAKESLEEP_PAPER_B=1`。计划中的配置数不能直接作为已经完成的实验数。

论文引用可使用[固定版本 v1.7.0](https://github.com/Wanwan-lll/WakeSleep-IoT/tree/v1.7.0)。[CITATION.cff](../CITATION.cff) 提供软件引用信息。
