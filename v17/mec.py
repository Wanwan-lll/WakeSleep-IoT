"""Sequential MEC extension of the repository's 8-service twin."""
import copy
import json
import math
import random

from common.env_resolver import REPO_ROOT
from iot_domains.edge_mec_k8s import BASE_ADJ_MEC, EdgeMECK8sEnv


def valid(action):
    i = action.get("primary_service") if isinstance(action, dict) else None
    return (type(i) is int and 0 <= i < 8 and
            action.get("tls_routing") in ("mtls13_strict", "quic_zero_rtt"))


def endpoints(wave):
    if wave < 13:
        return None
    return ((1, 2), (0, 4)) if wave < 15 else ((3, 4), (1, 5))


def trace_services():
    path = REPO_ROOT / "configs/mec_trace.json"
    if not path.is_file():
        raise FileNotFoundError("Build the Alibaba replay first with python -m v17.trace --input data_raw")
    return json.loads(path.read_text(encoding="utf-8"))["services"]


def workload(cfg, source, seed):
    """Exogenous schedule. Generate independent of policy actions, including reroute demand."""
    rng = random.Random(seed)
    baseline = [rng.uniform(47, 66) for _ in range(8)]
    trace = trace_services() if source == "alibaba" else None
    width = cfg["source_steps"]
    selected = {i * width // cfg["steps_per_wave"] for i in range(cfg["steps_per_wave"])}
    for t in range(cfg["source_waves"] * width):
        w = 1 + t // width
        rise = min(1., max(0., (t + 1 - 4*width) / (4*width)))
        rates = []
        for i, r in enumerate(baseline):
            x = (trace[i]["relative_rate"][t * cfg["step_s"] // 60]
                 if source == "alibaba" else rng.uniform(.93, 1.07))
            rates.append(r * x * (1 + .82 * rise))
        # Advance the RNG for omitted observations so both modes see identical inputs.
        if w not in cfg["wave_ids"] or t % width not in selected:
            continue
        if endpoints(w):
            (_, failed), (_, backup) = endpoints(w)
            transfer = rates[failed] * .45
            rates[backup] += transfer
            rates[failed] -= transfer
        yield w, [round(x, 1) for x in rates]


def pressure(s, reg):
    return max(s["init_cpu"] / reg["max_cpu_pct"], s["init_p99"] / reg["p99_sla_ms"])


class Plant:
    def __init__(self):
        self.env = EdgeMECK8sEnv(mask_text_hop_roles=True)
        self.regimes = self.env.build_regimes(20)
        self.state = [dict(service_id=i, replicas=2, mem_gi=2.4, micro_batch=24, zstd_level=4)
                      for i in range(8)]
        self.tls = "mtls13_strict"

    def observe(self, t, wave, rates, live=None):
        reg = self.regimes[wave - 1].copy()
        # Hold the normal policy throughout the load ramp.
        if 5 <= wave <= 8:
            reg = dict(self.regimes[0], wave=wave, regime_id=f"MEC_W{wave:02d}_RAMP")
        adj = copy.deepcopy(BASE_ADJ_MEC)
        if endpoints(wave):
            (a, b), (c, d) = endpoints(wave)
            adj[a][b] = adj[b][a] = 0.
            adj[c][d] = adj[d][c] = .8
        nodes = [dict(s, rps=r) for s, r in zip(self.state, rates)]
        stat = self.env._compute_metrics(nodes, adj, self.tls)
        for s, m in zip(nodes, stat["svc"]):
            s.update(init_cpu=m["cpu_pct"], init_p99=m["p99_ms"])
        if live:
            for s, m in zip(nodes, live["services"]):
                s.update(replicas=m["ready"], init_p99=m["p99_ms"], rps=m["rps"])
                # The test service exposes busy time as a capacity estimate, not measured CPU.
                s["init_cpu"] = m["utilization_pct"]
            reg.update(p99_sla_ms=live["target_ms"], summary=(
                f"HTTP replica-only testbed. Target P99 <= {live['target_ms']}ms. "
                f"CPU field estimates utilization. Use 1..{live['max_replicas']} replicas. "
                f"Set tls_routing='{reg['req_tls']}' as metadata."))
        root = max(range(8), key=lambda i: pressure(nodes[i], reg))
        sc = self.env._build_scenario_from_state(f"stream_{t}", reg, 1, root, adj, nodes)
        sc.prompt_text += f"\nObserved routing={self.tls}. CPU limit={reg['max_cpu_pct']}%."
        sla = sum(n["init_p99"] > reg["p99_sla_ms"] for n in nodes)
        info = dict(sla_services=sla, p99_ms=max(n["init_p99"] for n in nodes),
                    replicas=[n["replicas"] for n in nodes], rps=[n["rps"] for n in nodes],
                    routing=self.tls, phase=reg["phase"], topology=endpoints(wave))
        if live:
            info.update(http=live, sla_services=sum(
                m["p99_ms"] > live["target_ms"] or m["errors"] > 0 for m in live["services"]))
        else:
            audit = self.env.verify_action(sc, dict(primary_service=root, tls_routing=self.tls))
            info.update(host_gi=sum(stat["host_mem"]), violation=audit.phi_violation,
                        constraints_failed=not audit.passed, hw_failed=audit.hw_envelope_violated)
        return sc, info

    def commit(self, sc, action):
        """One tick actuation delay. No implicit oracle action or retry on failure."""
        info = dict(valid=valid(action), raw_pass=False, projected_pass=False,
                    projected=False, changed=False, blocked=False, delta=[0] * 8)
        if not info["valid"]:
            return info
        info["raw_pass"] = self.env.verify_action(sc, action).passed
        safe, info["projected"] = self.env.project_action_envelope(sc, action)
        res = self.env.verify_action(sc, safe)
        info.update(projected_pass=res.passed, blocked=res.hw_envelope_violated)
        if not info["blocked"]:
            new = self.env.transition(sc, safe)
            info["delta"] = [a["replicas"] - b["replicas"] for a, b in zip(new, self.state)]
            keys = ("replicas", "zstd_level", "mem_gi", "micro_batch")
            info["changed"] = self.tls != safe["tls_routing"] or any(
                a[k] != b[k] for a, b in zip(new, self.state) for k in keys)
            self.state, self.tls = new, safe["tls_routing"]
        return info


def rule(name, env, sc):
    if name == "hold":
        return {}
    if name == "local_rule_guardrail":
        return env.edge_safety_guardrail(sc)
    reg = sc.meta["regime"]
    nodes = sc.node_states
    root = max(range(8), key=lambda i: nodes[i]["rps"])
    if name == "multi_rule":
        changes = {i: dict(replicas=4, mem_limit_gi=2.2, micro_batch=24, zstd_level=n["zstd_level"])
                   for i, n in enumerate(nodes) if n["rps"] > 70}
        if not changes:
            return {}
    elif name in ("reactive", "remote_rule"):
        changes = {}
        for i, n in enumerate(nodes):
            p = pressure(n, reg)
            reps = n["replicas"]
            if p > 1:
                reps += 1
            elif p < .55 and reps > 1:
                reps -= 1
            changes[i] = dict(replicas=min(12, reps), micro_batch=24, mem_limit_gi=2.4,
                              zstd_level=max(reg["min_zstd"], min(reg["max_zstd"], 4)))
    else:
        raise ValueError(name)
    return dict(primary_service=root, tls_routing=reg["req_tls"], **changes.pop(root),
                neighbor_adjustments={str(i): d for i, d in changes.items()})


def incidents(rows, stable, seconds):
    """An incident ends at the first good tick of a confirmed stable interval."""
    start = None
    good = 0
    out = []
    elapsed = [0]
    for i, row in enumerate(rows):
        elapsed.append(elapsed[-1] + row.get("interval_s", seconds))
        if row["sla_services"]:
            if start is None:
                start = i
            good = 0
        elif start is not None:
            good += 1
            if good == stable:
                out.append(dict(start=start, recovery_s=elapsed[i+1-stable] - elapsed[start]))
                start = None
    if start is not None:
        out.append(dict(start=start, recovery_s=None, observed_s=elapsed[-1] - elapsed[start]))
    return out


def percentile(values, q):
    return sorted(values)[max(0, math.ceil(q * len(values)) - 1)] if values else None
