# WakeSleep-IoT

**Wake–Sleep Adaptation for Edge IoT Reconfiguration Under Changing Network Topologies**

[Reproduction guide](docs/reproduction.md) · [中文说明](docs/zh.md) · [Cite the code](CITATION.cff)

How can an edge controller use past incidents to reconfigure a network when its topology and operating rules change, and cloud access is intermittent?

During **Wake**, a graph encoder turns telemetry and the current topology into prefix tokens. An edge model proposes a JSON action. A domain verifier checks the action against operating constraints. During **Sleep**, a cloud teacher revises sampled actions using verifier feedback. The edge model learns from these records through separate updates for persistent physical constraints and changing policies.

## Try a local run

Python 3.11 or 3.12 is recommended. Run these commands from the repository root. Only PyYAML is needed for this first example.

```bash
python -m pip install "PyYAML>=6,<7"
python -m v17.launch --experiment a --mode full --plan
python -m v17.suite cpu --mode pilot --index 0
```

The first command after installation prints the 26 scheduled configurations for the three-domain study. The second executes a 36-step synthetic MEC trajectory using the hold policy. It writes `steps.jsonl` and `summary.json` under `local_run_data/v17/pilot/<fingerprint>/cpu/hold_synthetic_2026_normal/`. These commands run without model downloads, GPU allocation or Kubernetes access.

## Experiments

| Protocol | What changes | Unit of evaluation | Entry point |
| --- | --- | --- | --- |
| **A · Three-domain reconfiguration** | Operating rules and graph structure in O-RAN, edge MEC and industrial microgrids | 20 waves, 540 evaluation cases and 120 rewired cases per configuration | [Method registry](scripts/methods.py) · [Report](scripts/report_a.py) |
| **B · Continuous MEC replay** | Service demand, connectivity, routes and operating rules | 240 successive steps per full trajectory, with state carried between waves | [Stream](v17/stream.py) · [Report](scripts/report_v17.py) |

Protocol A uses a common edge model across three simulated domains. Its MEC verifier differs from the optional live Kubernetes testbed in protocol B. The [guide](docs/reproduction.md) distinguishes scheduled configurations, completed outputs and the live testbed.

## Implementation map

| Component | Where to start |
| --- | --- |
| Graph encoding and local action generation | [Graph prefix](core/graph_prefix.py) · [Model wrapper](core/model_wrapper.py) |
| Teacher feedback and model updates | [Teacher](core/cloud_teacher_rollout.py) · [Sleep trainer](core/sleep_trainer.py) · [Null-space consolidation](core/nullspace_consolidator.py) |
| Scenario generation and action verification | [Data preparation](iot_domains/benchmark_loader.py) · [O-RAN](iot_domains/telecom_oran.py) · [MEC](iot_domains/edge_mec_k8s.py) · [Microgrid](iot_domains/industrial_microgrid.py) |
| Baselines and ablations | [Baselines](baselines/) · [Method definitions](scripts/methods.py) |
| Calibration, updates and optional testbed | [Calibration](v17/selfcheck.py) · [Deployment](v17/deploy.py) · [Kubernetes](v17/kube.py) |

## Release scope

This source release contains the algorithms, configuration templates, benchmark builders, evaluation code and tests. Supply model weights and upstream data separately. Checkpoints, adapters, raw or derived traces, sampled prompts, teacher records, run outputs and machine-specific configuration are excluded. Generated files are ignored by default.

To reference this implementation, use the [versioned source](https://github.com/Wanwan-lll/WakeSleep-IoT/tree/v1.7.0) and [software citation](CITATION.cff).
