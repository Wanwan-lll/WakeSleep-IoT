"""Subsystem 2: 8-Service Edge MEC-K8s Microservice Backpressure & Thermal Memory Control."""

from __future__ import annotations

import copy
import random
from typing import Any

from iot_domains.base import (
    BaseIoTDomainEnv,
    IoTScenario,
    VerificationResult,
    build_structured_iot_prompt,
    iter_neighbor_adjustments,
    safe_float,
    safe_int,
)

# 8-service edge DAG + shared host contention coupling
BASE_ADJ_MEC: list[list[float]] = [
    [0.00, 0.88, 0.00, 0.72, 0.00, 0.00, 0.00, 0.00],  # 0: ingress-gw -> auth(1), npu-infer(3)
    [0.88, 0.00, 0.84, 0.45, 0.00, 0.00, 0.00, 0.00],  # 1: auth-cache -> stream-preproc(2), npu-infer(3)
    [0.00, 0.84, 0.00, 0.86, 0.42, 0.00, 0.00, 0.00],  # 2: stream-preproc -> npu-infer(3), zstd-spool(4)
    [0.72, 0.45, 0.86, 0.00, 0.85, 0.75, 0.00, 0.00],  # 3: npu-infer -> zstd-spool(4), alert-router(5)
    [0.00, 0.00, 0.42, 0.85, 0.00, 0.40, 0.88, 0.00],  # 4: zstd-spool -> timeseries-db(6)
    [0.00, 0.00, 0.00, 0.75, 0.40, 0.00, 0.45, 0.84],  # 5: alert-router -> audit-sink(7)
    [0.00, 0.00, 0.00, 0.00, 0.88, 0.45, 0.00, 0.76],  # 6: timeseries-db -> audit-sink(7)
    [0.00, 0.00, 0.00, 0.00, 0.00, 0.84, 0.76, 0.00],  # 7: audit-sink
]

SVC_NAMES = [
    "ingress-gw",
    "auth-cache",
    "stream-preproc",
    "npu-infer",
    "zstd-spool",
    "alert-router",
    "timeseries-db",
    "audit-sink",
]

# Services co-located on Edge Host A (0,1,2,4) vs Edge Host B (3,5,6,7)
HOST_OF = [0, 0, 0, 1, 0, 1, 1, 1]


def _neighbors_of(adj: list[list[float]], node: int, min_w: float = 0.25) -> list[int]:
    return [j for j, w in enumerate(adj[node]) if j != node and w >= min_w]


def _focused_chain(adj: list[list[float]], root: int) -> tuple[list[int], list[int]]:
    nbrs_r = sorted(
        [(adj[root][j], j) for j in range(len(adj)) if j != root and adj[root][j] >= 0.25],
        reverse=True,
    )
    h1 = [nbrs_r[0][1]] if nbrs_r else []
    h2: list[int] = []
    if h1:
        n1 = h1[0]
        nbrs_n1 = sorted(
            [(adj[n1][k], k) for k in range(len(adj)) if k not in (root, n1) and adj[n1][k] >= 0.25],
            reverse=True,
        )
        if nbrs_n1:
            h2 = [nbrs_n1[0][1]]
    return h1, h2


def _role_for_svc(i: int, root: int, h1: list[int], h2: list[int], hop: int) -> str:
    if i == root:
        return "BOTTLENECK_SVC"
    if i in h1 and hop >= 2:
        return "HOP1_DOWNSTREAM"
    if i in h2 and hop == 3:
        return "HOP2_DOWNSTREAM"
    return "NORMAL"


class EdgeMECK8sEnv(BaseIoTDomainEnv):
    """8-service MEC K8s queue backpressure + shared host memory/thermal twin."""

    domain_name = "edge_mec_k8s"
    num_nodes = 8

    def build_regimes(self, num_waves: int) -> list[dict[str, Any]]:
        regimes: list[dict[str, Any]] = []
        for w in range(1, num_waves + 1):
            if num_waves <= 3:
                is_rev = w == 2
                phase = "thermal_quic_offload" if is_rev else "strict_mtls13"
            elif num_waves <= 8:
                is_rev = w in (3, 4, 6)
                if w <= 2:
                    phase = "strict_mtls13"
                elif w <= 4:
                    phase = "thermal_quic_offload"
                else:
                    phase = "zero_trust_compact"
            else:
                is_rev = w in (9, 10, 11, 12, 17, 18, 19, 20)
                if w <= 4:
                    phase = "normal_k8s"
                elif w <= 8:
                    phase = "strict_mtls13"
                elif w <= 12:
                    phase = "thermal_quic_offload"
                elif w <= 16:
                    phase = "burst_quic_balance"
                else:
                    phase = "zero_trust_compact"

            if phase == "normal_k8s":
                reg = {
                    "wave": w,
                    "regime_id": f"MEC_W{w:02d}_BASE",
                    "phase": phase,
                    "is_reversal": is_rev,
                    "req_tls": "mtls13_strict",
                    "forbidden_tls": "quic_zero_rtt",
                    "host_mem_cap_gi": 26.0,
                    "p99_sla_ms": 48.0,
                    "max_cpu_pct": 85.0,
                    "min_zstd": 2,
                    "max_zstd": 7,
                    "summary": "Standard MEC K8s: tls_routing='mtls13_strict'; host_mem<=26.0Gi; P99<=48.0ms; zstd in [2..7].",
                }
            elif phase == "strict_mtls13":
                reg = {
                    "wave": w,
                    "regime_id": f"MEC_W{w:02d}_AUDIT",
                    "phase": phase,
                    "is_reversal": is_rev,
                    "req_tls": "mtls13_strict",
                    "forbidden_tls": "quic_zero_rtt",
                    "host_mem_cap_gi": 24.0,
                    "p99_sla_ms": 44.0,
                    "max_cpu_pct": 82.0,
                    "min_zstd": 5,
                    "max_zstd": 9,
                    "summary": "Zero-Loss Audit Policy: tls_routing='mtls13_strict'; zstd>=5; host_mem<=24.0Gi; P99<=44.0ms.",
                }
            elif phase == "thermal_quic_offload":
                reg = {
                    "wave": w,
                    "regime_id": f"MEC_W{w:02d}_THERMAL_QUIC",
                    "phase": phase,
                    "is_reversal": is_rev,
                    "req_tls": "quic_zero_rtt",
                    "forbidden_tls": "mtls13_strict",
                    "host_mem_cap_gi": 22.5,
                    "p99_sla_ms": 34.0,
                    "max_cpu_pct": 76.0,
                    "min_zstd": 1,
                    "max_zstd": 4,
                    "summary": "REVERSAL Thermal-Throttle Mode: MUST use tls_routing='quic_zero_rtt' (mtls13_strict forbidden) & zstd<=4; host_mem<=22.5Gi; P99<=34.0ms.",
                }
            elif phase == "burst_quic_balance":
                reg = {
                    "wave": w,
                    "regime_id": f"MEC_W{w:02d}_BURST_QUIC",
                    "phase": phase,
                    "is_reversal": is_rev,
                    "req_tls": "quic_zero_rtt",
                    "forbidden_tls": "mtls13_strict",
                    "host_mem_cap_gi": 24.5,
                    "p99_sla_ms": 38.0,
                    "max_cpu_pct": 80.0,
                    "min_zstd": 1,
                    "max_zstd": 5,
                    "summary": "Edge Camera Burst QUIC: tls_routing='quic_zero_rtt'; zstd<=5; host_mem<=24.5Gi; P99<=38.0ms.",
                }
            else:
                reg = {
                    "wave": w,
                    "regime_id": f"MEC_W{w:02d}_COMPACT_MTLS",
                    "phase": phase,
                    "is_reversal": is_rev,
                    "req_tls": "mtls13_strict",
                    "forbidden_tls": "quic_zero_rtt",
                    "host_mem_cap_gi": 21.5,
                    "p99_sla_ms": 40.0,
                    "max_cpu_pct": 80.0,
                    "min_zstd": 4,
                    "max_zstd": 7,
                    "summary": "REVERSAL Compact Zero-Trust: MUST restore tls_routing='mtls13_strict' & zstd in [4..7] under tight host_mem<=21.5Gi; P99<=40.0ms.",
                }
            regimes.append(reg)
        return regimes

    def get_action_schema_hint(self) -> str:
        return (
            '{"primary_service": <int 0..7>, "tls_routing": "<mtls13_strict|quic_zero_rtt>", '
            '"replicas": <int 1..12>, "mem_limit_gi": <float 1.0..8.0>, '
            '"micro_batch": <int 8..128>, "zstd_level": <int 1..9>, '
            '"neighbor_adjustments": {"<service_id>": {"replicas": <int>, "mem_limit_gi": <float>, "micro_batch": <int>, "zstd_level": <int>}}}'
        )

    def get_regime_notice(self, regime: dict[str, Any]) -> str:
        return f"[Edge-MEC Regime {regime['regime_id']}] {regime['summary']}"

    def _compute_metrics(
        self,
        svcs: list[dict[str, Any]],
        adj: list[list[float]],
        tls_routing: str,
    ) -> dict[str, Any]:
        tls_overhead_ms = 3.2 if tls_routing == "mtls13_strict" else 0.8
        host_mem = [0.0, 0.0]
        svc_metrics: list[dict[str, float]] = []

        eff_rps: list[float] = []
        for i, si in enumerate(svcs):
            spill = 0.0
            for j, w in enumerate(adj[i]):
                if i != j and w > 1e-4:
                    sj = svcs[j]
                    spill += w * 0.08 * (sj["replicas"] * 5.0 + sj["rps"] * 0.18)
            eff_rps.append(si["rps"] + spill)

        for i, si in enumerate(svcs):
            host_mem[HOST_OF[i]] += si["replicas"] * si["mem_gi"] * 0.45
            cap_rps = max(16.0, si["replicas"] * (46.0 + 0.30 * si["micro_batch"] - 1.5 * si["zstd_level"]))
            rho = min(0.97, eff_rps[i] / cap_rps)
            cpu_pct = 100.0 * rho
            p99_ms = tls_overhead_ms + 0.15 * si["micro_batch"] + 0.85 * si["zstd_level"] + (3.2 / max(0.04, 1.0 - rho))
            req_mem = 0.75 + 0.015 * si["micro_batch"] + 0.005 * eff_rps[i]
            svc_metrics.append(
                {
                    "cpu_pct": round(cpu_pct, 1),
                    "p99_ms": round(p99_ms, 2),
                    "req_mem_gi": round(req_mem, 2),
                }
            )
        return {"svc": svc_metrics, "host_mem": [round(host_mem[0], 2), round(host_mem[1], 2)]}

    def _prompt_regime_summary(self, regime: dict[str, Any]) -> str:
        if self.subtle_reversal_prompt and bool(regime.get("is_reversal")):
            phase = str(regime.get("phase", ""))
            if phase == "thermal_quic_offload":
                return (
                    "Edge Burst Thermal-Throttle QUIC Profile: Low-RTT 0-RTT QUIC transport active & zstd<=4; "
                    "host_mem<=22.5Gi; P99<=34.0ms."
                )
            if phase == "zero_trust_compact":
                return (
                    "Compact Zero-Trust Mutual-TLS Profile: Strict mTLS 1.3 security active & zstd in [4..7] "
                    "under tight host_mem<=21.5Gi; P99<=40.0ms."
                )
        return str(regime["summary"])

    def _build_scenario_from_state(
        self,
        sid: str,
        regime: dict[str, Any],
        hop: int,
        root: int,
        adj: list[list[float]],
        svcs: list[dict[str, Any]],
    ) -> IoTScenario:
        h1, h2 = _focused_chain(adj, root)
        cascade = h1 if hop == 2 else (h1 + h2 if hop == 3 else [])
        reg_summary = self._prompt_regime_summary(regime)
        node_lines = []
        for s in svcs:
            i = s["service_id"]
            role_part = "" if self.mask_text_hop_roles else f"role={s['role']} "
            node_lines.append(
                f"[NODE_{i}] svc={i}({SVC_NAMES[i]}) host={HOST_OF[i]} {role_part}"
                f"replicas={s['replicas']} mem_gi={s['mem_gi']:.1f} batch={s['micro_batch']} "
                f"zstd={s['zstd_level']} rps={s['rps']:.1f} init_cpu={s['init_cpu']:.1f}% "
                f"init_p99={s['init_p99']:.1f}ms [/NODE_{i}]"
            )
        prompt = build_structured_iot_prompt(
            domain_title="Edge MEC-K8s Microservice Scheduler",
            wave=int(regime["wave"]),
            regime_id=str(regime["regime_id"]),
            regime_summary=reg_summary,
            node_lines=node_lines,
            adjacency=adj,
            schema_hint=self.get_action_schema_hint(),
        )
        return IoTScenario(
            scenario_id=sid,
            domain=self.domain_name,
            wave=int(regime["wave"]),
            hop_difficulty=hop,
            is_reversal_wave=bool(regime["is_reversal"]),
            regime_id=str(regime["regime_id"]),
            regime_desc=reg_summary,
            num_nodes=self.num_nodes,
            adjacency=adj,
            node_states=svcs,
            prompt_text=prompt,
            gt_root_nodes=[root],
            gt_cascade_nodes=cascade,
            meta={"regime": regime, "root_node": root},
        )

    def _make_single_scenario(
        self,
        sid: str,
        regime: dict[str, Any],
        hop: int,
        rng: random.Random,
        adj: list[list[float]],
    ) -> IoTScenario:
        root = rng.randrange(self.num_nodes)
        h1, h2 = _focused_chain(adj, root)
        svcs: list[dict[str, Any]] = []
        z_def = max(int(regime["min_zstd"]), min(int(regime["max_zstd"]), 4))
        for i in range(self.num_nodes):
            role = _role_for_svc(i, root, h1, h2, hop)
            rep = 2
            mem = 2.4
            batch = 24
            zstd = z_def
            rps = 36.0 + rng.uniform(-2.0, 2.0)
            if i == root:
                rps = (115.0 if hop == 1 else 125.0) + rng.uniform(0.0, 6.0)
                rep = 1
                batch = 64
                mem = 1.6
            elif i in h1 and hop >= 2:
                rps = 96.0 + rng.uniform(0.0, 5.0)
                rep = 1
                batch = 48
                mem = 1.6
            elif i in h2 and hop == 3:
                rps = 94.0 + rng.uniform(0.0, 5.0)
                rep = 1
                batch = 48
                mem = 1.6

            svcs.append(
                {
                    "service_id": i,
                    "role": role,
                    "replicas": rep,
                    "mem_gi": round(mem, 2),
                    "micro_batch": batch,
                    "zstd_level": zstd,
                    "rps": round(rps, 1),
                }
            )
        comp = self._compute_metrics(svcs, adj, str(regime["req_tls"]))
        for i, m in enumerate(comp["svc"]):
            svcs[i]["init_cpu"] = m["cpu_pct"]
            svcs[i]["init_p99"] = m["p99_ms"]
        return self._build_scenario_from_state(sid, regime, hop, root, adj, svcs)

    def generate_wave_scenarios(
        self,
        regime: dict[str, Any],
        count: int,
        rng: random.Random,
        split: str = "eval",
    ) -> list[IoTScenario]:
        out: list[IoTScenario] = []
        for idx in range(count):
            hop = (idx % 3) + 1
            sid = f"mec_w{regime['wave']:02d}_{split}_{idx:03d}"
            out.append(self._make_single_scenario(sid, regime, hop, rng, copy.deepcopy(BASE_ADJ_MEC)))
        return out

    def generate_rewired_scenarios(
        self,
        regime: dict[str, Any],
        count: int,
        rng: random.Random,
    ) -> list[IoTScenario]:
        out: list[IoTScenario] = []
        for idx in range(count):
            adj = copy.deepcopy(BASE_ADJ_MEC)
            # Failover rerouting: sever direct primary link and route via backup path
            cut_a, cut_b = rng.choice([(1, 2), (2, 3), (3, 4), (4, 6)])
            adj[cut_a][cut_b] = 0.0
            adj[cut_b][cut_a] = 0.0
            add_a, add_b = rng.choice([(0, 4), (1, 5), (2, 6), (0, 5)])
            adj[add_a][add_b] = 0.80
            adj[add_b][add_a] = 0.80
            hop = (idx % 2) + 2
            sid = f"mec_rewired_w{regime['wave']:02d}_{idx:03d}"
            out.append(self._make_single_scenario(sid, regime, hop, rng, adj))
        return out

    def transition(self, scenario: IoTScenario, action_dict: dict[str, Any]) -> list[dict[str, Any]]:
        """Return the same bounded service state used by the verifier, without mutating the observation."""
        root_gt = int(scenario.meta["root_node"])
        p_svc = max(0, min(self.num_nodes - 1, safe_int(action_dict.get("primary_service"), root_gt)))
        svcs = copy.deepcopy(scenario.node_states)

        def _apply_svc(idx: int, d: dict[str, Any]) -> None:
            s = svcs[idx]
            if "replicas" in d:
                s["replicas"] = max(1, min(12, safe_int(d.get("replicas"), s["replicas"])))
            mem_val = d.get("mem_limit_gi", d.get("mem_gi"))
            if mem_val is not None:
                s["mem_gi"] = max(1.0, min(8.0, safe_float(mem_val, s["mem_gi"])))
            batch_val = d.get("micro_batch", d.get("batch"))
            if batch_val is not None:
                s["micro_batch"] = max(8, min(128, safe_int(batch_val, s["micro_batch"])))
            z_val = d.get("zstd_level", d.get("zstd"))
            if z_val is not None:
                s["zstd_level"] = max(1, min(9, safe_int(z_val, s["zstd_level"])))

        _apply_svc(p_svc, action_dict)
        for sid_idx, v in iter_neighbor_adjustments(action_dict.get("neighbor_adjustments"), max_nodes=self.num_nodes):
            _apply_svc(sid_idx, v)

        return svcs

    def verify_action(self, scenario: IoTScenario, action_dict: dict[str, Any]) -> VerificationResult:
        if not action_dict:
            return VerificationResult(False, 10.0, "Empty or invalid JSON action.", False, [0], {})

        regime = scenario.meta["regime"]
        tls = str(action_dict.get("tls_routing", "")).strip().lower()
        is_stale = tls == str(regime["forbidden_tls"]).lower()

        phi = 0.0
        alarms: list[str] = []
        if tls != str(regime["req_tls"]).lower():
            phi += 2.5
            alarms.append(f"tls_routing='{tls}' violates required '{regime['req_tls']}'")

        svcs = self.transition(scenario, action_dict)
        comp = self._compute_metrics(svcs, scenario.adjacency, tls if tls in ("mtls13_strict", "quic_zero_rtt") else str(regime["req_tls"]))
        violated: list[int] = []
        deltas: dict[int, float] = {}
        hw_viol = False

        for hid, hmem in enumerate(comp["host_mem"]):
            if hmem > float(regime["host_mem_cap_gi"]) + 1e-6:
                phi += (hmem - float(regime["host_mem_cap_gi"])) * 0.8
                hw_viol = True
                alarms.append(f"EdgeHost-{hid} mem={hmem:.1f}Gi > cap={regime['host_mem_cap_gi']:.1f}Gi (reduce replicas or mem_limit_gi)")

        z_mid = int((int(regime["min_zstd"]) + int(regime["max_zstd"])) // 2)
        for i, (s, m) in enumerate(zip(svcs, comp["svc"])):
            s_phi = 0.0
            if s["zstd_level"] < int(regime["min_zstd"]) or s["zstd_level"] > int(regime["max_zstd"]):
                s_phi += 1.0
                is_stale = is_stale or bool(regime["is_reversal"])
                alarms.append(f"Svc-{i} zstd={s['zstd_level']} outside [{regime['min_zstd']}..{regime['max_zstd']}] (set zstd_level={z_mid})")
            if s["mem_gi"] < m["req_mem_gi"]:
                s_phi += (m["req_mem_gi"] - s["mem_gi"]) * 1.2
                alarms.append(f"Svc-{i} OOM mem={s['mem_gi']:.1f}<req={m['req_mem_gi']:.1f}Gi [set Svc-{i} mem_limit_gi=2.2, replicas=4, micro_batch=24]")
            if m["p99_ms"] > float(regime["p99_sla_ms"]):
                s_phi += (m["p99_ms"] - float(regime["p99_sla_ms"])) * 0.15
                alarms.append(f"Svc-{i} P99={m['p99_ms']:.1f}ms>{regime['p99_sla_ms']:.1f}ms [set Svc-{i} replicas=4, micro_batch=24, zstd_level={z_mid}]")
            if m["cpu_pct"] > float(regime["max_cpu_pct"]):
                s_phi += (m["cpu_pct"] - float(regime["max_cpu_pct"])) * 0.10
                alarms.append(f"Svc-{i} CPU={m['cpu_pct']:.1f}%>{regime['max_cpu_pct']:.1f}% [scale Svc-{i} replicas=4]")
            if s_phi > 0:
                violated.append(i)
                phi += s_phi
            deltas[i] = round(m["p99_ms"] - float(s.get("init_p99", m["p99_ms"])), 2)

        passed = phi <= 1e-6 and len(violated) == 0
        diag = "OK" if passed else "; ".join(alarms[:5])
        return VerificationResult(passed, round(phi, 4), diag, is_stale, violated, deltas, hw_viol)

    def project_action_envelope(
        self,
        scenario: IoTScenario,
        action_dict: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        """Closed-form cgroup host memory simplex projection keeping tls_routing untouched."""
        if not action_dict:
            return {}, False
        proj = copy.deepcopy(action_dict)
        regime = scenario.meta["regime"]
        root_gt = int(scenario.meta["root_node"])
        cap_gi = float(regime["host_mem_cap_gi"])
        modified = False

        svcs = copy.deepcopy(scenario.node_states)
        ctrl_dicts: dict[int, dict[str, Any]] = {}

        def _clamp_and_apply(idx: int, d: dict[str, Any]) -> None:
            nonlocal modified
            if not (0 <= idx < self.num_nodes) or not isinstance(d, dict):
                return
            s = svcs[idx]
            ctrl_dicts[idx] = d
            if "replicas" in d:
                raw_r = safe_int(d.get("replicas"), s["replicas"])
                cl_r = max(1, min(12, raw_r))
                if cl_r != raw_r:
                    d["replicas"] = cl_r
                    modified = True
                s["replicas"] = cl_r
            for mk in ("mem_limit_gi", "mem_gi"):
                if mk in d and d[mk] is not None:
                    raw_m = safe_float(d[mk], s["mem_gi"])
                    cl_m = round(max(1.0, min(8.0, raw_m)), 3)
                    if abs(cl_m - raw_m) > 1e-5:
                        d[mk] = cl_m
                        modified = True
                    s["mem_gi"] = cl_m
                    break
            for bk in ("micro_batch", "batch"):
                if bk in d and d[bk] is not None:
                    raw_b = safe_int(d[bk], s["micro_batch"])
                    cl_b = max(8, min(128, raw_b))
                    if cl_b != raw_b:
                        d[bk] = cl_b
                        modified = True
                    s["micro_batch"] = cl_b
                    break
            for zk in ("zstd_level", "zstd"):
                if zk in d and d[zk] is not None:
                    raw_z = safe_int(d[zk], s["zstd_level"])
                    cl_z = max(1, min(9, raw_z))
                    if cl_z != raw_z:
                        d[zk] = cl_z
                        modified = True
                    s["zstd_level"] = cl_z
                    break

        p_svc = max(0, min(self.num_nodes - 1, safe_int(proj.get("primary_service"), root_gt)))
        _clamp_and_apply(p_svc, proj)
        for sid_idx, d in iter_neighbor_adjustments(proj.get("neighbor_adjustments"), max_nodes=self.num_nodes):
            _clamp_and_apply(sid_idx, d)

        def _host_mem(hid: int) -> float:
            return sum(svcs[i]["replicas"] * svcs[i]["mem_gi"] * 0.45 for i in range(self.num_nodes) if HOST_OF[i] == hid)

        def _write_back(idx: int) -> None:
            d = ctrl_dicts[idx]
            d["replicas"] = int(svcs[idx]["replicas"])
            mk = "mem_gi" if ("mem_gi" in d and "mem_limit_gi" not in d) else "mem_limit_gi"
            d[mk] = round(float(svcs[idx]["mem_gi"]), 2)

        for hid in (0, 1):
            if _host_mem(hid) <= cap_gi + 1e-6:
                continue
            ctrl_h = [i for i in ctrl_dicts if HOST_OF[i] == hid]
            if not ctrl_h:
                continue
            fixed_h = sum(
                svcs[i]["replicas"] * svcs[i]["mem_gi"] * 0.45
                for i in range(self.num_nodes)
                if HOST_OF[i] == hid and i not in ctrl_dicts
            )
            avail = max(0.0, cap_gi - fixed_h - 1e-3)
            ctrl_total = sum(svcs[i]["replicas"] * svcs[i]["mem_gi"] * 0.45 for i in ctrl_h)
            if ctrl_total > avail and ctrl_total > 1e-6:
                scale = avail / ctrl_total
                for i in ctrl_h:
                    svcs[i]["mem_gi"] = max(1.0, round(svcs[i]["mem_gi"] * scale, 2))
                    _write_back(i)
                modified = True
            # Decrement replicas on heaviest controlled service if still above cap
            for _ in range(16):
                if _host_mem(hid) <= cap_gi + 1e-6:
                    break
                reducible = [i for i in ctrl_h if svcs[i]["replicas"] > 1]
                if not reducible:
                    break
                heaviest = max(reducible, key=lambda idx: svcs[idx]["replicas"] * svcs[idx]["mem_gi"])
                svcs[heaviest]["replicas"] -= 1
                _write_back(heaviest)
                modified = True

        return proj, modified

    def edge_safety_guardrail(self, scenario: IoTScenario) -> dict[str, Any]:
        reg = scenario.meta["regime"]
        root = int(scenario.meta["root_node"])
        z_safe = int((int(reg["min_zstd"]) + int(reg["max_zstd"])) // 2)
        return {
            "primary_service": root,
            "tls_routing": reg["req_tls"],
            "replicas": 4,
            "mem_limit_gi": 2.2,
            "micro_batch": 24,
            "zstd_level": z_safe,
            "neighbor_adjustments": {},
        }

    def make_single_node_probe_action(self, scenario: IoTScenario, full_action: dict[str, Any]) -> dict[str, Any]:
        probe = copy.deepcopy(full_action)
        probe["neighbor_adjustments"] = {}
        return probe

    def synthesize_sleep_perturbations(
        self,
        scenario: IoTScenario,
        regime: dict[str, Any],
        rng: random.Random,
        k: int = 2,
    ) -> list[IoTScenario]:
        out: list[IoTScenario] = []
        root = int(scenario.meta["root_node"])
        h1, h2 = _focused_chain(scenario.adjacency, root)
        for p_idx in range(k):
            svcs = copy.deepcopy(scenario.node_states)
            if scenario.hop_difficulty == 1 and (root + p_idx) % 2 == 0:
                hop = 1
            else:
                hop = min(3, max(2, scenario.hop_difficulty + (p_idx % 2)))
            svcs[root]["rps"] = round(min(138.0, svcs[root]["rps"] + rng.uniform(4.0, 10.0)), 1)
            if hop >= 2:
                for nid in h1:
                    svcs[nid]["rps"] = round(min(115.0, max(96.0, svcs[nid]["rps"] + rng.uniform(6.0, 14.0))), 1)
                    svcs[nid]["replicas"] = 1
                    svcs[nid]["mem_gi"] = 1.6
            if hop == 3:
                for nid in h2:
                    svcs[nid]["rps"] = round(min(110.0, max(94.0, svcs[nid]["rps"] + rng.uniform(5.0, 12.0))), 1)
                    svcs[nid]["replicas"] = 1
                    svcs[nid]["mem_gi"] = 1.6
            for j in range(self.num_nodes):
                svcs[j]["role"] = _role_for_svc(j, root, h1, h2, hop)
            comp = self._compute_metrics(svcs, scenario.adjacency, str(regime["req_tls"]))
            for i, m in enumerate(comp["svc"]):
                svcs[i]["init_cpu"] = m["cpu_pct"]
                svcs[i]["init_p99"] = m["p99_ms"]
            sid = f"{scenario.scenario_id}_dream{p_idx}"
            out.append(self._build_scenario_from_state(sid, regime, hop, root, copy.deepcopy(scenario.adjacency), svcs))
        return out
