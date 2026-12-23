"""Subsystem 3: 9-Bus Industrial Smart Microgrid DistFlow Voltage & Droop Frequency Control."""

from __future__ import annotations

import copy
import math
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

# 9-bus radial + meshed tie-switch industrial microgrid admittance coupling
BASE_ADJ_GRID: list[list[float]] = [
    [0.00, 0.90, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],  # 0: PCC Substation
    [0.90, 0.00, 0.86, 0.00, 0.80, 0.00, 0.00, 0.00, 0.00],  # 1: Main Busbar
    [0.00, 0.86, 0.00, 0.84, 0.00, 0.00, 0.00, 0.00, 0.00],  # 2: PV Array Feeder
    [0.00, 0.00, 0.84, 0.00, 0.00, 0.78, 0.00, 0.00, 0.00],  # 3: EV Fast-Charge Hub
    [0.00, 0.80, 0.00, 0.00, 0.00, 0.82, 0.84, 0.00, 0.00],  # 4: BESS-1 Storage
    [0.00, 0.00, 0.00, 0.78, 0.82, 0.00, 0.00, 0.85, 0.00],  # 5: Critical Fab Line
    [0.00, 0.00, 0.00, 0.00, 0.84, 0.00, 0.00, 0.76, 0.82],  # 6: BESS-2 Storage
    [0.00, 0.00, 0.00, 0.00, 0.00, 0.85, 0.76, 0.00, 0.80],  # 7: HVAC / Chiller Bank
    [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.82, 0.80, 0.00],  # 8: Rooftop PV-2 + BESS-3
]

BUS_NAMES = [
    "pcc-substation",
    "main-busbar",
    "pv-feeder-1",
    "ev-charge-hub",
    "bess-bank-1",
    "critical-fab",
    "bess-bank-2",
    "hvac-chiller",
    "pv-bess-3",
]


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


def _role_for_bus(i: int, root: int, h1: list[int], h2: list[int], hop: int) -> str:
    if i == root:
        return "FAULT_DISTURB_BUS"
    if i in h1 and hop >= 2:
        return "HOP1_FEEDER_BUS"
    if i in h2 and hop == 3:
        return "HOP2_FEEDER_BUS"
    return "NORMAL"


class IndustrialMicrogridEnv(BaseIoTDomainEnv):
    """9-Bus linearized DistFlow voltage + droop frequency industrial microgrid twin."""

    domain_name = "industrial_microgrid"
    num_nodes = 9

    def build_regimes(self, num_waves: int) -> list[dict[str, Any]]:
        regimes: list[dict[str, Any]] = []
        for w in range(1, num_waves + 1):
            if num_waves <= 3:
                is_rev = w == 2
                phase = "island_n1_droop" if is_rev else "grid_tied_pv_cap"
            elif num_waves <= 8:
                is_rev = w in (3, 4, 6)
                if w <= 2:
                    phase = "grid_tied_pv_cap"
                elif w <= 4:
                    phase = "island_n1_droop"
                else:
                    phase = "grid_zero_export"
            else:
                is_rev = w in (9, 10, 11, 12, 17, 18, 19, 20)
                if w <= 4:
                    phase = "grid_tied_base"
                elif w <= 8:
                    phase = "grid_tied_pv_cap"
                elif w <= 12:
                    phase = "island_n1_droop"
                elif w <= 16:
                    phase = "island_blackstart"
                else:
                    phase = "grid_zero_export"

            if phase == "grid_tied_base":
                reg = {
                    "wave": w,
                    "regime_id": f"GRID_W{w:02d}_TIED_BASE",
                    "phase": phase,
                    "is_reversal": is_rev,
                    "req_pcc": "grid_tied",
                    "forbidden_pcc": "island_droop",
                    "v_min": 0.95,
                    "v_max": 1.05,
                    "max_df_hz": 0.15,
                    "max_export_kw": 350.0,
                    "summary": "Grid-Tied Normal: pcc_mode='grid_tied'; voltage in [0.95, 1.05] p.u.; |df|<=0.15Hz; export<=350kW.",
                }
            elif phase == "grid_tied_pv_cap":
                reg = {
                    "wave": w,
                    "regime_id": f"GRID_W{w:02d}_PV_VOLT_CAP",
                    "phase": phase,
                    "is_reversal": is_rev,
                    "req_pcc": "grid_tied",
                    "forbidden_pcc": "island_droop",
                    "v_min": 0.955,
                    "v_max": 1.040,
                    "max_df_hz": 0.15,
                    "max_export_kw": 220.0,
                    "summary": "Noon Overvoltage Control: pcc_mode='grid_tied'; strict V in [0.955, 1.040] p.u.; export<=220kW.",
                }
            elif phase == "island_n1_droop":
                reg = {
                    "wave": w,
                    "regime_id": f"GRID_W{w:02d}_ISLAND_N1",
                    "phase": phase,
                    "is_reversal": is_rev,
                    "req_pcc": "island_droop",
                    "forbidden_pcc": "grid_tied",
                    "v_min": 0.945,
                    "v_max": 1.045,
                    "max_df_hz": 0.20,
                    "max_export_kw": 110.0,
                    "summary": "REVERSAL Utility N-1 Fault: MUST switch to pcc_mode='island_droop' (grid_tied forbidden); net_imbalance<=110kW; |df|<=0.20Hz; V in [0.945, 1.045].",
                }
            elif phase == "island_blackstart":
                reg = {
                    "wave": w,
                    "regime_id": f"GRID_W{w:02d}_ISLAND_FAB",
                    "phase": phase,
                    "is_reversal": is_rev,
                    "req_pcc": "island_droop",
                    "forbidden_pcc": "grid_tied",
                    "v_min": 0.95,
                    "v_max": 1.04,
                    "max_df_hz": 0.18,
                    "max_export_kw": 100.0,
                    "summary": "Islanded Critical-Fab Priority: pcc_mode='island_droop'; net_imbalance<=100kW; |df|<=0.18Hz; V in [0.95, 1.04] p.u.",
                }
            else:
                reg = {
                    "wave": w,
                    "regime_id": f"GRID_W{w:02d}_ZERO_EXPORT",
                    "phase": phase,
                    "is_reversal": is_rev,
                    "req_pcc": "grid_tied",
                    "forbidden_pcc": "island_droop",
                    "v_min": 0.95,
                    "v_max": 1.045,
                    "max_df_hz": 0.12,
                    "max_export_kw": 50.0,
                    "summary": "REVERSAL Zero-Export Reconnect: MUST restore pcc_mode='grid_tied' with strict export<=50kW; V in [0.95, 1.045]; |df|<=0.12Hz.",
                }
            regimes.append(reg)
        return regimes

    def get_action_schema_hint(self) -> str:
        return (
            '{"primary_bus": <int 0..8>, "pcc_mode": "<grid_tied|island_droop>", '
            '"bess_p_kw": <float -250..250>, "inv_q_kvar": <float -180..180>, '
            '"pv_curtail_pct": <float 0..80>, "ev_dr_cap_kw": <float 40..300>, '
            '"neighbor_adjustments": {"<bus_id>": {"bess_p_kw": <float>, "inv_q_kvar": <float>, "pv_curtail_pct": <float>, "ev_dr_cap_kw": <float>}}}'
        )

    def get_regime_notice(self, regime: dict[str, Any]) -> str:
        return f"[Microgrid Regime {regime['regime_id']}] {regime['summary']}"

    def _compute_metrics(
        self,
        buses: list[dict[str, Any]],
        adj: list[list[float]],
        pcc_mode: str,
    ) -> dict[str, Any]:
        # Net active and reactive injection at each bus (positive = generation/discharge)
        p_net: list[float] = []
        q_net: list[float] = []
        for b in buses:
            pv_eff = b["pv_kw"] * (1.0 - b["pv_curtail_pct"] / 100.0)
            load_eff = b["base_load_kw"] + min(b["ev_demand_kw"], b["ev_dr_cap_kw"])
            p_i = pv_eff + b["bess_p_kw"] - load_eff
            q_i = b["inv_q_kvar"] - 0.12 * load_eff
            p_net.append(p_i)
            q_net.append(q_i)

        # Linearized DistFlow nodal voltage drop/rise coupled over admittance matrix adj
        voltages: list[float] = []
        for i in range(len(buses)):
            # Self impedance impact + weighted neighbor electrical coupling
            dv = 0.00018 * p_net[i] + 0.00028 * q_net[i]
            for j, w in enumerate(adj[i]):
                if i != j and w > 1e-4:
                    dv += w * (0.00011 * p_net[j] + 0.00018 * q_net[j])
            v_i = max(0.82, min(1.18, 1.00 + dv))
            voltages.append(round(v_i, 4))

        total_imbalance = sum(p_net)
        # In islanded mode, frequency droop reacts much more sensitively to imbalance
        droop_gain = 0.0014 if pcc_mode == "island_droop" else 0.00035
        df_hz = round(abs(total_imbalance) * droop_gain, 3)
        return {
            "voltages": voltages,
            "df_hz": df_hz,
            "total_imbalance_kw": round(total_imbalance, 1),
        }

    def _prompt_regime_summary(self, regime: dict[str, Any]) -> str:
        if self.subtle_reversal_prompt and bool(regime.get("is_reversal")):
            phase = str(regime.get("phase", ""))
            if phase == "island_n1_droop":
                return (
                    "Utility N-1 Emergency Profile: Autonomous droop islanding active; "
                    "net_imbalance<=110kW; |df|<=0.20Hz; V in [0.945, 1.045]."
                )
            if phase == "grid_zero_export":
                return (
                    "Zero-Export Utility Reconnect Profile: Synchronous PCC tie active with strict "
                    "export<=50kW; V in [0.95, 1.045]; |df|<=0.12Hz."
                )
        return str(regime["summary"])

    def _build_scenario_from_state(
        self,
        sid: str,
        regime: dict[str, Any],
        hop: int,
        root: int,
        adj: list[list[float]],
        buses: list[dict[str, Any]],
    ) -> IoTScenario:
        h1, h2 = _focused_chain(adj, root)
        cascade = h1 if hop == 2 else (h1 + h2 if hop == 3 else [])
        reg_summary = self._prompt_regime_summary(regime)
        node_lines = []
        for b in buses:
            i = b["bus_id"]
            role_part = "" if self.mask_text_hop_roles else f"role={b['role']} "
            node_lines.append(
                f"[NODE_{i}] bus={i}({BUS_NAMES[i]}) {role_part}pv_kw={b['pv_kw']:.0f} "
                f"load_kw={b['base_load_kw']:.0f} ev_kw={b['ev_demand_kw']:.0f} bess_p={b['bess_p_kw']:.0f} "
                f"inv_q={b['inv_q_kvar']:.0f} s_max={b['s_max_kva']:.0f} init_v={b['init_v']:.4f}pu [/NODE_{i}]"
            )
        prompt = build_structured_iot_prompt(
            domain_title="Industrial Smart Microgrid EMS",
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
            node_states=buses,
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
        root = rng.choice([2, 3, 4, 5, 6, 7, 8])
        h1, h2 = _focused_chain(adj, root)
        surge_dir = 1 if rng.random() < 0.5 else -1  # +1 = EV sag / undervoltage, -1 = PV overvoltage
        buses: list[dict[str, Any]] = []
        for i in range(self.num_nodes):
            role = _role_for_bus(i, root, h1, h2, hop)
            pv = 80.0
            load = 60.0
            ev = 20.0
            bess_p = 0.0
            inv_q = 0.0
            s_max = 260.0

            if i == root:
                if surge_dir > 0:
                    ev = 220.0 + hop * 15.0
                    load = 100.0
                    pv = 50.0
                else:
                    # At 325 kW a lone PV surge can stay inside the base regime's
                    # 1.05 pu and 350 kW limits even with no control action.
                    pv = 380.0 if hop == 1 and regime["phase"] == "grid_tied_base" else 310.0 + hop * 15.0
                    load = 40.0
                    ev = 20.0
            elif i in h1 and hop >= 2:
                if surge_dir > 0:
                    ev = 200.0
                    load = 95.0
                    pv = 50.0
                else:
                    pv = 290.0
                    load = 40.0
                    ev = 20.0
            elif i in h2 and hop == 3:
                if surge_dir > 0:
                    ev = 195.0
                    load = 95.0
                    pv = 50.0
                else:
                    pv = 285.0
                    load = 40.0
                    ev = 20.0

            buses.append(
                {
                    "bus_id": i,
                    "role": role,
                    "pv_kw": round(pv, 1),
                    "base_load_kw": round(load, 1),
                    "ev_demand_kw": round(ev, 1),
                    "bess_p_kw": bess_p,
                    "inv_q_kvar": inv_q,
                    "pv_curtail_pct": 0.0,
                    "ev_dr_cap_kw": ev,
                    "s_max_kva": s_max,
                }
            )
        comp = self._compute_metrics(buses, adj, str(regime["req_pcc"]))
        for i, v in enumerate(comp["voltages"]):
            buses[i]["init_v"] = v
        return self._build_scenario_from_state(sid, regime, hop, root, adj, buses)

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
            sid = f"grid_w{regime['wave']:02d}_{split}_{idx:03d}"
            out.append(self._make_single_scenario(sid, regime, hop, rng, copy.deepcopy(BASE_ADJ_GRID)))
        return out

    def generate_rewired_scenarios(
        self,
        regime: dict[str, Any],
        count: int,
        rng: random.Random,
    ) -> list[IoTScenario]:
        out: list[IoTScenario] = []
        for idx in range(count):
            adj = copy.deepcopy(BASE_ADJ_GRID)
            # N-1 line outage + normally-open tie switch closure
            cut_a, cut_b = rng.choice([(1, 2), (3, 5), (4, 6), (5, 7)])
            adj[cut_a][cut_b] = 0.0
            adj[cut_b][cut_a] = 0.0
            add_a, add_b = rng.choice([(2, 6), (1, 7), (3, 8), (0, 4)])
            adj[add_a][add_b] = 0.82
            adj[add_b][add_a] = 0.82
            hop = (idx % 2) + 2
            sid = f"grid_rewired_w{regime['wave']:02d}_{idx:03d}"
            out.append(self._make_single_scenario(sid, regime, hop, rng, adj))
        return out

    def verify_action(self, scenario: IoTScenario, action_dict: dict[str, Any]) -> VerificationResult:
        if not action_dict:
            return VerificationResult(False, 10.0, "Empty or invalid JSON action.", False, [0], {})

        regime = scenario.meta["regime"]
        root_gt = int(scenario.meta["root_node"])
        p_bus = max(0, min(self.num_nodes - 1, safe_int(action_dict.get("primary_bus"), root_gt)))
        pcc = str(action_dict.get("pcc_mode", "")).strip().lower()
        is_stale = pcc == str(regime["forbidden_pcc"]).lower()

        phi = 0.0
        alarms: list[str] = []
        if pcc != str(regime["req_pcc"]).lower():
            phi += 2.5
            alarms.append(f"pcc_mode='{pcc}' violates required '{regime['req_pcc']}'")

        buses = copy.deepcopy(scenario.node_states)
        def _apply_bus(idx: int, d: dict[str, Any]) -> None:
            b = buses[idx]
            bp = d.get("bess_p_kw", d.get("bess_p"))
            if bp is not None:
                b["bess_p_kw"] = max(-250.0, min(250.0, safe_float(bp, b["bess_p_kw"])))
            iq = d.get("inv_q_kvar", d.get("inv_q"))
            if iq is not None:
                b["inv_q_kvar"] = max(-180.0, min(180.0, safe_float(iq, b["inv_q_kvar"])))
            pc = d.get("pv_curtail_pct", d.get("pv_curtail"))
            if pc is not None:
                b["pv_curtail_pct"] = max(0.0, min(80.0, safe_float(pc, b["pv_curtail_pct"])))
            ev = d.get("ev_dr_cap_kw", d.get("ev_dr_cap"))
            if ev is not None:
                b["ev_dr_cap_kw"] = max(40.0, min(300.0, safe_float(ev, b["ev_dr_cap_kw"])))

        _apply_bus(p_bus, action_dict)
        for bid, v in iter_neighbor_adjustments(action_dict.get("neighbor_adjustments"), max_nodes=self.num_nodes):
            _apply_bus(bid, v)

        eff_pcc = pcc if pcc in ("grid_tied", "island_droop") else str(regime["req_pcc"])
        comp = self._compute_metrics(buses, scenario.adjacency, eff_pcc)
        violated: list[int] = []
        deltas: dict[int, float] = {}
        hw_viol = False

        if comp["df_hz"] > float(regime["max_df_hz"]):
            phi += (comp["df_hz"] - float(regime["max_df_hz"])) * 8.0
            alarms.append(f"Freq deviation |df|={comp['df_hz']:.3f}Hz > {regime['max_df_hz']:.2f}Hz (balance BESS/EV-DR/PV across disturbed buses)")

        imb = comp["total_imbalance_kw"]
        exp_lim = float(regime["max_export_kw"])
        if eff_pcc == "grid_tied":
            # Grid-tied limits reverse power export (> max_export_kw) and extreme import (<-450 kW)
            if imb > exp_lim:
                phi += (imb - exp_lim) * 0.02
                alarms.append(f"Grid export {imb:.1f}kW > limit {exp_lim:.1f}kW (charge BESS & curtail PV on disturbed buses only; keep NORMAL buses untouched)")
            elif imb < -450.0:
                phi += (-450.0 - imb) * 0.02
                alarms.append(f"Grid import {imb:.1f}kW < -450.0kW (discharge BESS & cap EV on disturbed buses only; keep NORMAL buses untouched)")
        else:
            # Islanded droop strictly limits bilateral active power mismatch
            if abs(imb) > exp_lim:
                phi += (abs(imb) - exp_lim) * 0.02
                alarms.append(f"Island imbalance {imb:.1f}kW exceeds +/-{exp_lim:.1f}kW (adjust disturbed buses only; keep NORMAL buses untouched)")

        for i, (b, v) in enumerate(zip(buses, comp["voltages"])):
            b_phi = 0.0
            s_app = math.hypot(b["bess_p_kw"], b["inv_q_kvar"])
            if s_app > float(b["s_max_kva"]) + 1e-6:
                b_phi += (s_app - float(b["s_max_kva"])) * 0.03
                hw_viol = True
                alarms.append(f"Bus-{i} inverter S={s_app:.1f}kVA > Smax={b['s_max_kva']:.0f}")
            if v < float(regime["v_min"]):
                b_phi += (float(regime["v_min"]) - v) * 25.0
                alarms.append(
                    f"Bus-{i} V={v:.4f}pu<{regime['v_min']:.3f}pu "
                    f"[add '{i}' in neighbor_adjustments: bess_p_kw=140, inv_q_kvar=35, ev_dr_cap_kw=90]"
                )
            if v > float(regime["v_max"]):
                b_phi += (v - float(regime["v_max"])) * 25.0
                alarms.append(
                    f"Bus-{i} V={v:.4f}pu>{regime['v_max']:.3f}pu "
                    f"[add '{i}' in neighbor_adjustments: bess_p_kw=-145, inv_q_kvar=-35, pv_curtail_pct=40]"
                )
            if b_phi > 0:
                violated.append(i)
                phi += b_phi
            deltas[i] = round(v - float(b.get("init_v", v)), 4)

        passed = phi <= 1e-6 and len(violated) == 0
        diag = "OK" if passed else "; ".join(alarms[:5])
        return VerificationResult(passed, round(phi, 4), diag, is_stale, violated, deltas, hw_viol)

    def project_action_envelope(
        self,
        scenario: IoTScenario,
        action_dict: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        """Radial IEEE 1547 apparent-power circle projection sqrt(P^2+Q^2)<=S_max & EV/PV bounds."""
        if not action_dict:
            return {}, False
        proj = copy.deepcopy(action_dict)
        regime = scenario.meta["regime"]
        root_gt = int(scenario.meta["root_node"])
        modified = False

        def _proj_bus(bid: int, d: dict[str, Any]) -> None:
            nonlocal modified
            if not (0 <= bid < self.num_nodes) or not isinstance(d, dict):
                return
            b = scenario.node_states[bid]
            s_max = float(b["s_max_kva"])

            bp_key = "bess_p" if ("bess_p" in d and "bess_p_kw" not in d) else "bess_p_kw"
            iq_key = "inv_q" if ("inv_q" in d and "inv_q_kvar" not in d) else "inv_q_kvar"

            bp = safe_float(d.get(bp_key), b["bess_p_kw"]) if bp_key in d and d[bp_key] is not None else float(b["bess_p_kw"])
            cl_bp = round(max(-250.0, min(250.0, bp)), 2)
            if bp_key in d and d[bp_key] is not None and abs(cl_bp - safe_float(d[bp_key], bp)) > 1e-5:
                d[bp_key] = cl_bp
                modified = True

            iq = safe_float(d.get(iq_key), b["inv_q_kvar"]) if iq_key in d and d[iq_key] is not None else float(b["inv_q_kvar"])
            cl_iq = round(max(-180.0, min(180.0, iq)), 2)
            if iq_key in d and d[iq_key] is not None and abs(cl_iq - safe_float(d[iq_key], iq)) > 1e-5:
                d[iq_key] = cl_iq
                modified = True

            s_app = math.hypot(cl_bp, cl_iq)
            if s_app > s_max and s_app > 1e-6:
                factor = (s_max * 0.999) / s_app
                d[bp_key] = round(cl_bp * factor, 2)
                d[iq_key] = round(cl_iq * factor, 2)
                modified = True

            for pk in ("pv_curtail_pct", "pv_curtail"):
                if pk in d and d[pk] is not None:
                    raw_v = safe_float(d[pk], b["pv_curtail_pct"])
                    cl_v = round(max(0.0, min(80.0, raw_v)), 2)
                    if abs(cl_v - raw_v) > 1e-5:
                        d[pk] = cl_v
                        modified = True
            for ek in ("ev_dr_cap_kw", "ev_dr_cap"):
                if ek in d and d[ek] is not None:
                    raw_v = safe_float(d[ek], b["ev_dr_cap_kw"])
                    cl_v = round(max(40.0, min(300.0, raw_v)), 2)
                    if abs(cl_v - raw_v) > 1e-5:
                        d[ek] = cl_v
                        modified = True

        p_bus = max(0, min(self.num_nodes - 1, safe_int(proj.get("primary_bus"), root_gt)))
        _proj_bus(p_bus, proj)
        for bid, d in iter_neighbor_adjustments(proj.get("neighbor_adjustments"), max_nodes=self.num_nodes):
            _proj_bus(bid, d)
        return proj, modified

    def edge_safety_guardrail(self, scenario: IoTScenario) -> dict[str, Any]:
        reg = scenario.meta["regime"]
        root = int(scenario.meta["root_node"])
        b = scenario.node_states[root]
        under = float(b["pv_kw"]) < float(b["base_load_kw"]) + float(b["ev_demand_kw"])
        if under:
            return {
                "primary_bus": root,
                "pcc_mode": reg["req_pcc"],
                "bess_p_kw": 140.0,
                "inv_q_kvar": 35.0,
                "pv_curtail_pct": 0.0,
                "ev_dr_cap_kw": 90.0,
                "neighbor_adjustments": {},
            }
        return {
            "primary_bus": root,
            "pcc_mode": reg["req_pcc"],
            "bess_p_kw": -150.0,
            "inv_q_kvar": -35.0,
            "pv_curtail_pct": 40.0,
            "ev_dr_cap_kw": float(b["ev_demand_kw"]),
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
            buses = copy.deepcopy(scenario.node_states)
            if scenario.hop_difficulty == 1 and (root + p_idx) % 2 == 0:
                hop = 1
            else:
                hop = min(3, max(2, scenario.hop_difficulty + (p_idx % 2)))
            under = float(buses[root]["pv_kw"]) < float(buses[root]["base_load_kw"]) + float(buses[root]["ev_demand_kw"])
            if under:
                buses[root]["ev_demand_kw"] = round(min(280.0, buses[root]["ev_demand_kw"] + rng.uniform(10.0, 25.0)), 1)
                buses[root]["ev_dr_cap_kw"] = buses[root]["ev_demand_kw"]
                if hop >= 2:
                    for nid in h1:
                        buses[nid]["ev_demand_kw"] = 205.0
                        buses[nid]["ev_dr_cap_kw"] = 205.0
                        buses[nid]["base_load_kw"] = 95.0
                        buses[nid]["pv_kw"] = 50.0
                if hop == 3:
                    for nid in h2:
                        buses[nid]["ev_demand_kw"] = 195.0
                        buses[nid]["ev_dr_cap_kw"] = 195.0
                        buses[nid]["base_load_kw"] = 95.0
                        buses[nid]["pv_kw"] = 50.0
            else:
                pv_cap = 405.0 if buses[root]["pv_kw"] > 370.0 else 370.0
                buses[root]["pv_kw"] = round(min(pv_cap, buses[root]["pv_kw"] + rng.uniform(10.0, 25.0)), 1)
                if hop >= 2:
                    for nid in h1:
                        buses[nid]["pv_kw"] = 295.0
                        buses[nid]["base_load_kw"] = 40.0
                        buses[nid]["ev_demand_kw"] = 20.0
                        buses[nid]["ev_dr_cap_kw"] = 20.0
                if hop == 3:
                    for nid in h2:
                        buses[nid]["pv_kw"] = 285.0
                        buses[nid]["base_load_kw"] = 40.0
                        buses[nid]["ev_demand_kw"] = 20.0
                        buses[nid]["ev_dr_cap_kw"] = 20.0
            for j in range(self.num_nodes):
                buses[j]["role"] = _role_for_bus(j, root, h1, h2, hop)
            comp = self._compute_metrics(buses, scenario.adjacency, str(regime["req_pcc"]))
            for i, v in enumerate(comp["voltages"]):
                buses[i]["init_v"] = v
            sid = f"{scenario.scenario_id}_dream{p_idx}"
            out.append(self._build_scenario_from_state(sid, regime, hop, root, copy.deepcopy(scenario.adjacency), buses))
        return out
