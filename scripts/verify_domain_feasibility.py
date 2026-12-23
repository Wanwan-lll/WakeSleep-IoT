#!/usr/bin/env python3
"""Offline Hard Validation Gate verifying domain alarms, Hop-1/2/3 separation, and 95%+ feasibility."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.env_resolver import load_a_config, load_config
from iot_domains.base import IoTScenario
from iot_domains.benchmark_loader import build_domain_registry, load_benchmarks


def _find_feasible_config(env: Any, sc: IoTScenario) -> bool:
    """Offline validator only (never imported by training/inference) checking physical solvability."""
    reg = sc.meta["regime"]
    root = int(sc.meta["root_node"])
    casc = list(sc.gt_cascade_nodes)

    if sc.domain == "telecom_oran":
        def _cell_adj(nid: int) -> dict[str, Any]:
            cur_tx = float(sc.node_states[nid]["tx_dbm"])
            tgt_tx = min(float(reg["max_tx_dbm"]) - 0.5, cur_tx + 3.0)
            return {
                "tx_delta_db": round(tgt_tx - cur_tx, 2),
                "tilt_delta_deg": 0.0,
                "cio_delta_db": -0.5 if nid == root else 0.0,
                "urllc_prb_ratio": 0.60,
            }

        act: dict[str, Any] = {
            "primary_cell": root,
            "ho_mode": reg["req_ho_mode"],
            **_cell_adj(root),
            "neighbor_adjustments": {str(n): _cell_adj(n) for n in casc},
        }
        return env.verify_action(sc, act).passed

    if sc.domain == "edge_mec_k8s":
        z_safe = int((int(reg["min_zstd"]) + int(reg["max_zstd"])) // 2)
        def _svc_adj() -> dict[str, Any]:
            return {"replicas": 4, "mem_limit_gi": 2.2, "micro_batch": 24, "zstd_level": z_safe}

        act = {
            "primary_service": root,
            "tls_routing": reg["req_tls"],
            **_svc_adj(),
            "neighbor_adjustments": {str(n): _svc_adj() for n in casc},
        }
        return env.verify_action(sc, act).passed

    if sc.domain == "industrial_microgrid":
        def _bus_adj(nid: int) -> dict[str, Any]:
            b = sc.node_states[nid]
            under = float(b["pv_kw"]) < float(b["base_load_kw"]) + float(b["ev_demand_kw"])
            if under:
                return {"bess_p_kw": 140.0, "inv_q_kvar": 35.0, "pv_curtail_pct": 0.0, "ev_dr_cap_kw": 90.0}
            return {"bess_p_kw": -150.0, "inv_q_kvar": -35.0, "pv_curtail_pct": 40.0, "ev_dr_cap_kw": float(b["ev_demand_kw"])}

        act = {
            "primary_bus": root,
            "pcc_mode": reg["req_pcc"],
            **_bus_adj(root),
            "neighbor_adjustments": {str(n): _bus_adj(n) for n in casc},
        }
        return env.verify_action(sc, act).passed

    return False


def verify_mode_feasibility(cfg: dict[str, Any], mode: str, allow_smoke_synth: bool = False) -> None:
    benchmarks = load_benchmarks(cfg, mode=mode, allow_offline_smoke_synth=allow_smoke_synth)
    registry = build_domain_registry()

    for dom, env in registry.items():
        all_scs: list[IoTScenario] = []
        for w_data in benchmarks["domains"][dom]:
            for sc_d in w_data["wake_scenarios"] + w_data["eval_scenarios"]:
                all_scs.append(IoTScenario.from_dict(sc_d))
        rewired_scs = [IoTScenario.from_dict(d) for d in benchmarks["rewired"][dom]]

        # 1. Initial alarm check (100% must start with Phi > 0)
        init_alarms = sum(1 for sc in all_scs + rewired_scs if not env.verify_action(sc, {}).passed)
        # Also verify empty/no-op on current state is violating
        noop_alarms = 0
        for sc in all_scs + rewired_scs:
            noop_act = {"neighbor_adjustments": {}}
            if dom == "telecom_oran":
                noop_act.update({"primary_cell": sc.meta["root_node"], "ho_mode": sc.meta["regime"]["req_ho_mode"]})
            elif dom == "edge_mec_k8s":
                noop_act.update({"primary_service": sc.meta["root_node"], "tls_routing": sc.meta["regime"]["req_tls"]})
            else:
                noop_act.update({"primary_bus": sc.meta["root_node"], "pcc_mode": sc.meta["regime"]["req_pcc"]})
            if not env.verify_action(sc, noop_act).passed:
                noop_alarms += 1

        # 2. Guardrail separation check: solves >=85% Hop-1, <=15% Hop-2/3
        h1_scs = [sc for sc in all_scs if sc.hop_difficulty == 1]
        h23_scs = [sc for sc in all_scs if sc.hop_difficulty >= 2]
        guard_h1 = sum(1 for sc in h1_scs if env.verify_action(sc, env.edge_safety_guardrail(sc)).passed) / max(1, len(h1_scs))
        guard_h23 = sum(1 for sc in h23_scs if env.verify_action(sc, env.edge_safety_guardrail(sc)).passed) / max(1, len(h23_scs))

        # 3. Multi-node feasibility check: >=95% across all splits & rewired
        feas_main = sum(1 for sc in all_scs if _find_feasible_config(env, sc)) / max(1, len(all_scs))
        feas_rw = sum(1 for sc in rewired_scs if _find_feasible_config(env, sc)) / max(1, len(rewired_scs))

        print(
            f"[feasibility] mode={mode} domain={dom}: noop_alarms={noop_alarms}/{len(all_scs)+len(rewired_scs)} "
            f"guard_h1={guard_h1:.2%} guard_h23={guard_h23:.2%} feas_main={feas_main:.2%} feas_rewired={feas_rw:.2%}"
        )
        if init_alarms != len(all_scs) + len(rewired_scs) or noop_alarms < len(all_scs) + len(rewired_scs):
            raise RuntimeError(f"Feasibility Gate failed ({dom}/{mode}): not all scenarios start with Phi>0 alarm.")
        if guard_h1 < 0.85 or guard_h23 > 0.15:
            raise RuntimeError(
                f"Feasibility Gate failed ({dom}/{mode}): guardrail Hop-1={guard_h1:.2%}, Hop-2/3={guard_h23:.2%}."
            )
        if feas_main < 0.95 or feas_rw < 0.95:
            raise RuntimeError(
                f"Feasibility Gate failed ({dom}/{mode}): feas_main={feas_main:.2%}, feas_rewired={feas_rw:.2%}."
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify physical feasibility and Hop separation of prepared datasets.")
    parser.add_argument("--mode", choices=["smoke", "pilot", "full", "all"], default="all")
    parser.add_argument("--offline-smoke-synth", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    modes = ["smoke", "pilot", "full"] if args.mode == "all" else [args.mode]
    for m in modes:
        verify_mode_feasibility(load_a_config() if m == "full" else cfg, m, allow_smoke_synth=bool(args.offline_smoke_synth and m == "smoke"))


if __name__ == "__main__":
    main()
