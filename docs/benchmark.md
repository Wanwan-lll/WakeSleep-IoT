# Benchmark protocol

These examples cover the simulation and evaluation components. The full training and inference code will be released here upon paper acceptance.

## Three-domain evaluation

The default seed is 2026. [The generator](../wakesleep/cases.py) uses one pseudorandom stream in a fixed domain order. Each domain supplies 20 waves with six Wake cases and nine evaluation cases per wave. Each wave’s evaluation prompts are unique and disjoint from its Wake prompts. This constraint is local to the domain and wave.

| Domain | Wake | Evaluation | Rewired |
| --- | ---: | ---: | ---: |
| Telecom O-RAN | 120 | 180 | 40 |
| Edge MEC | 120 | 180 | 40 |
| Industrial microgrid | 120 | 180 | 40 |
| Total | 360 | 540 | 120 |

The separate rewiring test uses the final operating regime. Its denominator counts scenarios. Different scenarios can share an adjacency matrix. The command `python -m wakesleep evaluate` scores the guardrail directly with the domain verifier, keeping the 540 evaluation and 120 rewired verdicts separate. The guardrail uses the simulator’s incident location. Declare that access when reporting comparisons.

To score a custom decision rule, pass a function accepting the simulator and a case. The example below groups verdicts by hop difficulty.

```python
from wakesleep.evaluation import counts, evaluate

def controller(env, case):
    return env.edge_safety_guardrail(case)

for group in counts(evaluate(controller), group="hop"):
    print(group)
```

The exported cases include simulator-only metadata and ground-truth annotations for auditing. When evaluating a telemetry-only controller, limit its observations to the allowed telemetry, graph and operating rules. Keep evaluation annotations out of the policy inputs.

## Stateful MEC replay

Run `python -m wakesleep mec --help` for command options. Each controller starts in the same state. Conditions are measured before applying that tick’s action, and state persists between waves. The replay models eight services. It does not create Kubernetes resources or send network requests.

| Mode | Waves | Sampled ticks | Seconds per tick |
| --- | --- | ---: | ---: |
| `pilot` | 1, 8, 9, 13, 17, 20 | 36 | 10 |
| `full` | 1 through 20 | 240 | 10 |

The pilot samples six ticks per selected wave. Use full mode to evaluate the continuous 40-minute schedule. Workload rises in waves 5–8. The operating rules and routing graph change during the replay. Topology changes start at wave 13.

| Controller | Decision rule |
| --- | --- |
| `hold` | Keep the current configuration. |
| `local_rule_guardrail` | Apply the single-service guardrail locally. |
| `multi_rule` | Adjust services exceeding a fixed request-rate threshold. |
| `reactive` | Scale locally using CPU and latency pressure. |
| `remote_rule` | Apply the same reactive policy over a virtual link, holding configuration on timeout. |

The link profiles are `normal`, `high_rtt`, `limited`, `random`, `prolonged` and `recovery`. The last two disconnect the controller during waves 9–20 and 9–16 respectively. The virtual remote policy has a two-second deadline. Communication time is calculated from serialized message sizes, bandwidth and RTT. The full configuration includes 241 bytes of fixed instruction overhead. No actual model endpoint is contacted.

### Reading the summary

- `sla_s` counts seconds in which at least one service exceeds its latency target. `service_sla_s` adds those seconds across services.
- `replica_s` sums active replicas times the tick duration. `scale_reversals` counts changes in the sign of a service’s nonzero replica adjustments.
- Recovery requires three successive compliant observations. The recovery time ends at the first of those three. `censored` counts incidents that remain unconfirmed at the end and are excluded from `recovery_median_s`.
- `raw_pass` and `projected_pass` count verifications before and after hardware-limit projection. An empty action keeps state and does not count as a successful verification.
- `up_bytes`, `down_bytes` and `virtual_link_s` describe simulated communication. They do not measure physical network traffic.

## Optional trace input

Obtain `MSRTQps_0.tar.gz` and `MSRTQps_1.tar.gz` from [Alibaba Cluster Trace Microservices v2021](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-microservices-v2021) under the upstream terms. Put both archives in `data_raw/`. The [trace builder](../wakesleep/trace.py) checks the SHA-256 of each input. It selects eight services using the first 20 minutes and normalizes their following 40 minutes by their own calibration means.

```bash
python -m wakesleep.trace --input data_raw
python -m wakesleep mec --mode full --trace data_raw/mec_trace.json --link recovery --output outputs/alibaba
```

Keep separate output folders for different commands and seeds. Running the same command with the same output path replaces its previous reports.
