# WakeSleep-IoT 代码公开计划

**论文录用后，我们将在本仓库公开完整的 Wake–Sleep 方法实现及论文实验复现脚本。** 公开地址保持不变。

当前版本提供网络场景生成、动作校验、评价指标、规则基线和连续 MEC 回放。图前缀编码、零空间更新和 Wake–Sleep 智能体仅提供[接口定义](../wakesleep/interfaces.py)。当前示例用于核查实验环境与评价方式，不能用于复现论文中学习模型的成绩。

## 本地运行

在项目根目录使用 Python 3.11 或 3.12 执行。默认示例只需要标准库，无需 GPU、模型权重和外部数据。

```bash
python -m wakesleep evaluate
python -m wakesleep mec --link recovery
python -m unittest discover -s tests -v
```

- 第一条命令使用仿真器提供的单节点规则，分别报告 O-RAN、边缘 MEC 与工业微电网的通过数。常规评估共 540 个场景，拓扑重连另有 120 个场景。
- 第二条命令在相同负载下比较 5 个 CPU 控制器。默认取 6 个波次中的 36 步。加上 `--mode full` 可连续回放 20 个波次、240 步。
- 第三条命令检查样本划分、动作生效时序、断连及恢复等行为。

可用 `python -m wakesleep generate --output outputs/cases` 生成三域场景。指标定义、输入范围以及可选的 Alibaba 轨迹构建方式见[实验协议](benchmark.md)。

本仓库不分发模型权重、训练记录、原始轨迹和论文实验结果文件。
