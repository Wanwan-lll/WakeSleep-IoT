# WakeSleep-IoT

**Wake–Sleep Adaptation for Edge IoT Reconfiguration Under Changing Network Topologies**

[Quick start](#quick-start) · [Benchmark protocol](docs/benchmark.md) · [中文说明](docs/zh.md) · [Software citation](CITATION.cff)

## Code availability

**We will publicly release the complete Wake–Sleep implementation and the scripts needed to reproduce the paper’s experiments in this repository upon acceptance of the paper.**

论文录用后，我们将在本仓库公开完整的 Wake–Sleep 方法实现及论文实验复现脚本。

The current release lets readers generate the evaluation cases, inspect the verifiers and run CPU baselines locally. It contains no model weights, training records, raw traces or paper result files.

| Component | Availability |
| --- | --- |
| Three-domain scenario generators, topology changes and verifiers | [Available](wakesleep/domains/) |
| Case evaluation and five CPU controllers for MEC replay | [Available](wakesleep/evaluation.py) · [Replay](wakesleep/replay.py) |
| Offline examples and regression tests | [Available](tests/test_benchmarks.py) |
| Graph prefix encoder, null-space consolidation and Wake–Sleep agent | [Interfaces only](wakesleep/interfaces.py) |
| Full model implementation, teacher feedback, training, learned baselines and paper reproduction scripts | Upon acceptance |

## Quick start

Use Python 3.11 or 3.12. The examples run on CPU with the standard library. They require no model downloads, API keys or cluster access.

```bash
git clone https://github.com/Wanwan-lll/WakeSleep-IoT.git
cd WakeSleep-IoT
python -m wakesleep evaluate
python -m wakesleep mec --link recovery
python -m unittest discover -s tests -v
```

The first example evaluates the simulator’s single-node guardrail on O-RAN, edge MEC and industrial microgrid cases. It reports separate counts for the original and rewired topologies. The second compares five controllers on the same workload during a simulated connection outage. Neither example runs the proposed learned model.

## What to inspect

| Question | Command | Output |
| --- | --- | --- |
| Which cases are used? | `python -m wakesleep generate --output outputs/cases` | Six local JSON files with original and rewired scenarios |
| How are individual actions scored? | `python -m wakesleep evaluate --output outputs/eval` | One verdict per case in `guardrail.jsonl` |
| What happens during a longer outage? | `python -m wakesleep mec --mode full --link prolonged --output outputs/mec` | Five 240-step traces and `summary.json` |

The [protocol guide](docs/benchmark.md) documents the split, metric definitions, controller inputs and optional Alibaba replay. Cite the [versioned benchmark](https://github.com/Wanwan-lll/WakeSleep-IoT/tree/benchmark-v1.0.0) when referring to this release.
