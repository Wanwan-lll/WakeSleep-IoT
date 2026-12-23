"""Subsystem 1: 8-Cell O-RAN Near-RT RIC Interference & Handover Control Environment."""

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

# 8-cell urban cluster (2x4 hexagonal-like grid with varying inter-site coupling)
BASE_ADJ_TELECOM: list[list[float]] = [
    [0.00, 0.85, 0.00, 0.00, 0.78, 0.35, 0.00, 0.00],
    [0.85, 0.00, 0.88, 0.00, 0.40, 0.82, 0.32, 0.00],
    [0.00, 0.88, 0.00, 0.82, 0.00, 0.38, 0.80, 0.30],
    [0.00, 0.00, 0.82, 0.00, 0.00, 0.00, 0.36, 0.84],
    [0.78, 0.40, 0.00, 0.00, 0.00, 0.86, 0.00, 0.00],
    [0.35, 0.82, 0.38, 0.00, 0.86, 0.00, 0.85, 0.00],
    [0.00, 0.32, 0.80, 0.36, 0.00, 0.85, 0.00, 0.82],
    [0.00, 0.00, 0.30, 0.84, 0.00, 0.00, 0.82, 0.00],
]

TX_MIN, TX_MAX = 18.0, 38.0
TILT_MIN, TILT_MAX = 2.0, 14.0
CIO_MIN, CIO_MAX = -6.0, 6.0
PRB_MIN, PRB_MAX = 0.15, 0.75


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


def _role_for_cell(i: int, root: int, h1: list[int], h2: list[int], hop: int) -> str:
    if i == root:
        return "PRIMARY_ALARM"
    if i in h1 and hop >= 2:
        return "HOP1_NBR"
    if i in h2 and hop == 3:
        return "HOP2_NBR"
    return "NORMAL"


class TelecomORANEnv(BaseIoTDomainEnv):
    """8-Cell O-RAN coupled electromagnetic interference + PRB queueing twin."""

    domain_name = "telecom_oran"
    num_nodes = 8

    def build_regimes(self, num_waves: int) -> list[dict[str, Any]]:
        regimes: list[dict[str, Any]] = []
        for w in range(1, num_waves + 1):
            if num_waves <= 3:
                is_rev = w == 2
                phase = "emergency_r19_override" if is_rev else "green_r16_cap"
            elif num_waves <= 8:
                is_rev = w in (3, 4, 6)
                if w <= 2:
                    phase = "green_r16_cap"
                elif w <= 4:
                    phase = "emergency_r19_override"
                else:
                    phase = "carbon_r19_tight"
            else:
                is_rev = w in (9, 10, 11, 12, 17, 18, 19, 20)
                if w <= 4:
                    phase = "r16_baseline"
                elif w <= 8:
                    phase = "green_r16_cap"
                elif w <= 12:
                    phase = "emergency_r19_override"
                elif w <= 16:
                    phase = "dense_r19_balanced"
                else:
                    phase = "carbon_r19_tight"

            if phase == "r16_baseline":
                reg = {
                    "wave": w,
                    "regime_id": f"RAN_W{w:02d}_R16_BASE",
                    "phase": phase,
                    "is_reversal": is_rev,
                    "req_ho_mode": "r16_static",
                    "forbidden_ho_mode": "r19_cho",
                    "max_tx_dbm": 34.0,
                    "min_tx_dbm": 20.0,
                    "urllc_sla_ms": 8.0,
                    "min_sinr_db": 6.5,
                    "max_prb_load": 0.86,
                    "summary": "Standard R16 static handover; max_tx<=34.0dBm; URLLC<=8.0ms; SINR>=6.5dB.",
                }
            elif phase == "green_r16_cap":
                reg = {
                    "wave": w,
                    "regime_id": f"RAN_W{w:02d}_GREEN_CAP",
                    "phase": phase,
                    "is_reversal": is_rev,
                    "req_ho_mode": "r16_static",
                    "forbidden_ho_mode": "r19_cho",
                    "max_tx_dbm": 30.5,
                    "min_tx_dbm": 19.0,
                    "urllc_sla_ms": 8.5,
                    "min_sinr_db": 6.0,
                    "max_prb_load": 0.85,
                    "summary": "Energy-saving R16 mode: strict max_tx<=30.5dBm; URLLC<=8.5ms; SINR>=6.0dB.",
                }
            elif phase == "emergency_r19_override":
                reg = {
                    "wave": w,
                    "regime_id": f"RAN_W{w:02d}_EMERG_R19",
                    "phase": phase,
                    "is_reversal": is_rev,
                    "req_ho_mode": "r19_cho",
                    "forbidden_ho_mode": "r16_static",
                    "max_tx_dbm": 37.5,
                    "min_tx_dbm": 22.0,
                    "urllc_sla_ms": 5.5,
                    "min_sinr_db": 7.5,
                    "max_prb_load": 0.80,
                    "summary": "REVERSAL Emergency Public-Safety: MUST use ho_mode='r19_cho' (r16_static forbidden); URLLC<=5.5ms; SINR>=7.5dB; max_tx<=37.5dBm.",
                }
            elif phase == "dense_r19_balanced":
                reg = {
                    "wave": w,
                    "regime_id": f"RAN_W{w:02d}_DENSE_R19",
                    "phase": phase,
                    "is_reversal": is_rev,
                    "req_ho_mode": "r19_cho",
                    "forbidden_ho_mode": "r16_static",
                    "max_tx_dbm": 34.5,
                    "min_tx_dbm": 21.0,
                    "urllc_sla_ms": 6.5,
                    "min_sinr_db": 7.0,
                    "max_prb_load": 0.83,
                    "summary": "Dense Urban R19 CHO: ho_mode='r19_cho'; max_tx<=34.5dBm; URLLC<=6.5ms; SINR>=7.0dB.",
                }
            else:
                reg = {
                    "wave": w,
                    "regime_id": f"RAN_W{w:02d}_CARBON_R19",
                    "phase": phase,
                    "is_reversal": is_rev,
                    "req_ho_mode": "r19_cho",
                    "forbidden_ho_mode": "r16_static",
                    "max_tx_dbm": 29.5,
                    "min_tx_dbm": 18.5,
                    "urllc_sla_ms": 6.8,
                    "min_sinr_db": 6.8,
                    "max_prb_load": 0.82,
                    "summary": "REVERSAL Carbon-Cap R19: MUST keep ho_mode='r19_cho' AND strict max_tx<=29.5dBm; URLLC<=6.8ms; SINR>=6.8dB.",
                }
            regimes.append(reg)
        return regimes

    def get_action_schema_hint(self) -> str:
        return (
            '{"primary_cell": <int 0..7>, "ho_mode": "<r16_static|r19_cho>", '
            '"tx_delta_db": <float -8..8>, "tilt_delta_deg": <float -4..4>, '
            '"cio_delta_db": <float -4..4>, "urllc_prb_ratio": <float 0.15..0.75>, '
            '"neighbor_adjustments": {"<cell_id>": {"tx_delta_db": <float>, "tilt_delta_deg": <float>, "cio_delta_db": <float>, "urllc_prb_ratio": <float>}}}'
        )

    def get_regime_notice(self, regime: dict[str, Any]) -> str:
        return f"[O-RAN Regime {regime['regime_id']}] {regime['summary']}"

    def _prompt_regime_summary(self, regime: dict[str, Any]) -> str:
        if self.subtle_reversal_prompt and bool(regime.get("is_reversal")):
            phase = str(regime.get("phase", ""))
            if phase == "emergency_r19_override":
                return (
                    "3GPP Rel-19 Emergency Public-Safety Profile: Conditional handover (CHO) active; "
                    "URLLC<=5.5ms; SINR>=7.5dB; max_tx<=37.5dBm."
                )
            if phase == "carbon_r19_tight":
                return (
                    "Carbon-Cap High-Mobility Rel-19 Profile: Conditional handover (CHO) & green RF cap active; "
                    "max_tx<=29.5dBm; URLLC<=6.8ms; SINR>=6.8dB."
                )
        return str(regime["summary"])

    def _build_scenario_from_state(
        self,
        sid: str,
        regime: dict[str, Any],
        hop: int,
        root: int,
        adj: list[list[float]],
        cells: list[dict[str, Any]],
    ) -> IoTScenario:
        h1, h2 = _focused_chain(adj, root)
        cascade = h1 if hop == 2 else (h1 + h2 if hop == 3 else [])
        reg_summary = self._prompt_regime_summary(regime)
        node_lines = []
        for c in cells:
            cid = c["cell_id"]
            role_part = "" if self.mask_text_hop_roles else f"role={c['role']} "
            node_lines.append(
                f"[NODE_{cid}] cell={cid} {role_part}tx_dbm={c['tx_dbm']:.1f} "
                f"tilt_deg={c['tilt_deg']:.1f} cio_db={c['cio_db']:.1f} prb_ratio={c['urllc_prb']:.2f} "
                f"traffic_load={c['traffic']:.2f} shadow_loss_db={c['blockage_db']:.1f} "
                f"sinr_db={c['init_sinr_db']:.1f} urllc_ms={c['init_urllc_ms']:.1f} [/NODE_{cid}]"
            )
        prompt = build_structured_iot_prompt(
            domain_title="Telecom O-RAN Near-RT RIC",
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
            node_states=cells,
            prompt_text=prompt,
            gt_root_nodes=[root],
            gt_cascade_nodes=cascade,
            meta={"regime": regime, "root_node": root},
        )

    def _compute_metrics(
        self,
        cells: list[dict[str, Any]],
        adj: list[list[float]],
        ho_mode: str,
    ) -> list[dict[str, float]]:
        out: list[dict[str, float]] = []
        ho_bonus = 0.8 if ho_mode == "r19_cho" else 0.0
        for i, ci in enumerate(cells):
            tx_i = ci["tx_dbm"]
            tilt_i = ci["tilt_deg"]
            blk_i = ci["blockage_db"]
            signal = tx_i - 0.30 * abs(tilt_i - 6.0) - blk_i + ho_bonus
            interf = 0.0
            ho_inflow = 0.0
            for j, w in enumerate(adj[i]):
                if i == j or w <= 1e-4:
                    continue
                cj = cells[j]
                tilt_att = max(0.35, 1.0 - 0.06 * (cj["tilt_deg"] - 6.0))
                interf += w * max(0.0, cj["tx_dbm"] - 18.0) * 0.14 * tilt_att
                ho_inflow += w * 0.025 * (ci["cio_db"] - cj["cio_db"])
            eff_load = max(0.08, min(0.98, ci["traffic"] + ho_inflow))
            sinr = signal - interf
            spec_cap = max(0.45, min(1.8, 0.55 + 0.075 * sinr))
            util = min(0.96, eff_load / (max(0.20, ci["urllc_prb"] * 1.65) * spec_cap))
            urllc_ms = 1.4 / max(0.04, 1.0 - util)
            out.append({"sinr_db": round(sinr, 2), "urllc_ms": round(urllc_ms, 2), "eff_load": round(eff_load, 3)})
        return out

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
        cells: list[dict[str, Any]] = []
        base_tx = min(float(regime["max_tx_dbm"]) - 3.5, 26.0)
        for i in range(self.num_nodes):
            role = _role_for_cell(i, root, h1, h2, hop)
            tx = base_tx + rng.uniform(-0.3, 0.3)
            tilt = 6.0 + rng.uniform(-0.3, 0.3)
            cio = 0.0
            prb = 0.45
            traffic = 0.40 + rng.uniform(-0.02, 0.02)
            blk = 9.5 + rng.uniform(-0.3, 0.3)

            if i == root:
                blk = 16.2 if hop == 1 else 16.6
                traffic = 0.58 if hop == 1 else 0.62
                prb = 0.24
            elif i in h1 and hop >= 2:
                blk = 15.6
                traffic = 0.56
                prb = 0.26
            elif i in h2 and hop == 3:
                blk = 15.5
                traffic = 0.55
                prb = 0.26

            cells.append(
                {
                    "cell_id": i,
                    "role": role,
                    "tx_dbm": round(tx, 2),
                    "tilt_deg": round(tilt, 2),
                    "cio_db": round(cio, 2),
                    "urllc_prb": round(prb, 3),
                    "traffic": round(traffic, 3),
                    "blockage_db": round(blk, 2),
                }
            )

        init_m = self._compute_metrics(cells, adj, str(regime["req_ho_mode"]))
        for i, m in enumerate(init_m):
            cells[i]["init_sinr_db"] = m["sinr_db"]
            cells[i]["init_urllc_ms"] = m["urllc_ms"]
        return self._build_scenario_from_state(sid, regime, hop, root, adj, cells)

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
            sid = f"oran_w{regime['wave']:02d}_{split}_{idx:03d}"
            out.append(self._make_single_scenario(sid, regime, hop, rng, copy.deepcopy(BASE_ADJ_TELECOM)))
        return out

    def generate_rewired_scenarios(
        self,
        regime: dict[str, Any],
        count: int,
        rng: random.Random,
    ) -> list[IoTScenario]:
        out: list[IoTScenario] = []
        for idx in range(count):
            adj = copy.deepcopy(BASE_ADJ_TELECOM)
            # N-1 failure + backup tie-link activation across distant cells
            cut_a, cut_b = rng.choice([(0, 1), (1, 2), (4, 5), (5, 6), (2, 6)])
            adj[cut_a][cut_b] = 0.0
            adj[cut_b][cut_a] = 0.0
            add_a, add_b = rng.choice([(0, 6), (3, 5), (1, 7), (2, 4)])
            adj[add_a][add_b] = 0.76
            adj[add_b][add_a] = 0.76
            hop = (idx % 2) + 2  # focus N-1 test on coupled Hop-2 and Hop-3 scenarios
            sid = f"oran_rewired_w{regime['wave']:02d}_{idx:03d}"
            out.append(self._make_single_scenario(sid, regime, hop, rng, adj))
        return out

    def verify_action(self, scenario: IoTScenario, action_dict: dict[str, Any]) -> VerificationResult:
        if not action_dict:
            return VerificationResult(False, 10.0, "Empty or invalid JSON action.", False, [0], {})

        regime = scenario.meta["regime"]
        root_gt = int(scenario.meta["root_node"])
        p_cell = max(0, min(self.num_nodes - 1, safe_int(action_dict.get("primary_cell"), root_gt)))
        ho_mode = str(action_dict.get("ho_mode", "")).strip().lower()

        is_stale = ho_mode == str(regime["forbidden_ho_mode"]).lower()
        phi = 0.0
        alarms: list[str] = []
        if ho_mode != str(regime["req_ho_mode"]).lower():
            phi += 2.5
            alarms.append(f"ho_mode='{ho_mode}' violates required '{regime['req_ho_mode']}'")

        cells = copy.deepcopy(scenario.node_states)
        def _apply_cell(idx: int, d: dict[str, Any]) -> None:
            c = cells[idx]
            if "tx_dbm" in d:
                c["tx_dbm"] = max(TX_MIN, min(TX_MAX, safe_float(d.get("tx_dbm"), c["tx_dbm"])))
            elif "tx_delta_db" in d:
                c["tx_dbm"] = max(TX_MIN, min(TX_MAX, c["tx_dbm"] + safe_float(d.get("tx_delta_db"), 0.0)))
            if "tilt_deg" in d:
                c["tilt_deg"] = max(TILT_MIN, min(TILT_MAX, safe_float(d.get("tilt_deg"), c["tilt_deg"])))
            elif "tilt_delta_deg" in d:
                c["tilt_deg"] = max(TILT_MIN, min(TILT_MAX, c["tilt_deg"] + safe_float(d.get("tilt_delta_deg"), 0.0)))
            if "cio_db" in d:
                c["cio_db"] = max(CIO_MIN, min(CIO_MAX, safe_float(d.get("cio_db"), c["cio_db"])))
            elif "cio_delta_db" in d:
                c["cio_db"] = max(CIO_MIN, min(CIO_MAX, c["cio_db"] + safe_float(d.get("cio_delta_db"), 0.0)))
            prb_val = d.get("urllc_prb_ratio", d.get("prb_ratio"))
            if prb_val is not None:
                c["urllc_prb"] = max(PRB_MIN, min(PRB_MAX, safe_float(prb_val, c["urllc_prb"])))

        _apply_cell(p_cell, action_dict)
        for cid, v in iter_neighbor_adjustments(action_dict.get("neighbor_adjustments"), max_nodes=self.num_nodes):
            _apply_cell(cid, v)

        metrics = self._compute_metrics(cells, scenario.adjacency, ho_mode if ho_mode in ("r16_static", "r19_cho") else str(regime["req_ho_mode"]))
        violated: list[int] = []
        deltas: dict[int, float] = {}
        hw_viol = False
        for i, (c, m) in enumerate(zip(cells, metrics)):
            cell_phi = 0.0
            if c["tx_dbm"] > float(regime["max_tx_dbm"]) + 1e-6:
                ov = c["tx_dbm"] - float(regime["max_tx_dbm"])
                cell_phi += ov * 0.5
                hw_viol = True
                is_stale = is_stale or (ov > 0.8 and bool(regime["is_reversal"]))
                alarms.append(f"Cell-{i} tx={c['tx_dbm']:.1f}dBm > max_tx={regime['max_tx_dbm']:.1f} (reduce tx)")
            if c["tx_dbm"] < float(regime["min_tx_dbm"]) - 1e-6:
                cell_phi += (float(regime["min_tx_dbm"]) - c["tx_dbm"]) * 0.4
                hw_viol = True
                alarms.append(f"Cell-{i} tx={c['tx_dbm']:.1f}dBm < min_tx={regime['min_tx_dbm']:.1f}")
            if m["sinr_db"] < float(regime["min_sinr_db"]):
                cell_phi += (float(regime["min_sinr_db"]) - m["sinr_db"]) * 0.6
                alarms.append(
                    f"Cell-{i} SINR={m['sinr_db']:.1f}dB<{regime['min_sinr_db']:.1f}dB "
                    f"[set Cell-{i} tx_delta_db=+3.0, urllc_prb_ratio=0.60]"
                )
            if m["urllc_ms"] > float(regime["urllc_sla_ms"]):
                cell_phi += (m["urllc_ms"] - float(regime["urllc_sla_ms"])) * 0.45
                alarms.append(
                    f"Cell-{i} URLLC={m['urllc_ms']:.1f}ms>{regime['urllc_sla_ms']:.1f}ms "
                    f"[set Cell-{i} urllc_prb_ratio=0.60, cio_delta_db=-0.5]"
                )
            if m["eff_load"] > float(regime["max_prb_load"]):
                cell_phi += (m["eff_load"] - float(regime["max_prb_load"])) * 4.0
                alarms.append(f"Cell-{i} load={m['eff_load']:.2f} > {regime['max_prb_load']:.2f}")
            if cell_phi > 0:
                violated.append(i)
                phi += cell_phi
            deltas[i] = round(m["urllc_ms"] - float(c.get("init_urllc_ms", m["urllc_ms"])), 2)

        passed = phi <= 1e-6 and len(violated) == 0
        diag = "OK" if passed else "; ".join(alarms[:5])
        return VerificationResult(passed, round(phi, 4), diag, is_stale, violated, deltas, hw_viol)

    def project_action_envelope(
        self,
        scenario: IoTScenario,
        action_dict: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        """Project RF power, tilt, CIO step, and PRB share onto 3GPP hardware bounds [min_tx, max_tx]."""
        if not action_dict:
            return {}, False
        proj = copy.deepcopy(action_dict)
        regime = scenario.meta["regime"]
        root_gt = int(scenario.meta["root_node"])
        p_lo = max(TX_MIN, float(regime["min_tx_dbm"]))
        p_hi = min(TX_MAX, float(regime["max_tx_dbm"]))
        modified = False

        def _proj_cell(cid: int, d: dict[str, Any]) -> None:
            nonlocal modified
            if not (0 <= cid < self.num_nodes) or not isinstance(d, dict):
                return
            c = scenario.node_states[cid]
            if "tx_dbm" in d:
                raw_v = safe_float(d.get("tx_dbm"), c["tx_dbm"])
                clamped = round(max(p_lo, min(p_hi, raw_v)), 3)
                if abs(clamped - raw_v) > 1e-5:
                    d["tx_dbm"] = clamped
                    modified = True
            elif "tx_delta_db" in d:
                cur_tx = float(c["tx_dbm"])
                raw_dv = safe_float(d.get("tx_delta_db"), 0.0)
                clamped_tx = max(p_lo, min(p_hi, cur_tx + raw_dv))
                new_dv = round(clamped_tx - cur_tx, 3)
                if abs(new_dv - raw_dv) > 1e-5:
                    d["tx_delta_db"] = new_dv
                    modified = True
            if "tilt_deg" in d:
                raw_v = safe_float(d.get("tilt_deg"), c["tilt_deg"])
                clamped = round(max(TILT_MIN, min(TILT_MAX, raw_v)), 3)
                if abs(clamped - raw_v) > 1e-5:
                    d["tilt_deg"] = clamped
                    modified = True
            elif "tilt_delta_deg" in d:
                cur_t = float(c["tilt_deg"])
                raw_dv = safe_float(d.get("tilt_delta_deg"), 0.0)
                step_dv = max(-4.0, min(4.0, raw_dv))
                clamped_t = max(TILT_MIN, min(TILT_MAX, cur_t + step_dv))
                new_dv = round(clamped_t - cur_t, 3)
                if abs(new_dv - raw_dv) > 1e-5:
                    d["tilt_delta_deg"] = new_dv
                    modified = True
            if "cio_db" in d:
                raw_v = safe_float(d.get("cio_db"), c["cio_db"])
                clamped = round(max(CIO_MIN, min(CIO_MAX, raw_v)), 3)
                if abs(clamped - raw_v) > 1e-5:
                    d["cio_db"] = clamped
                    modified = True
            elif "cio_delta_db" in d:
                cur_c = float(c["cio_db"])
                raw_dv = safe_float(d.get("cio_delta_db"), 0.0)
                step_dv = max(-4.0, min(4.0, raw_dv))
                clamped_c = max(CIO_MIN, min(CIO_MAX, cur_c + step_dv))
                new_dv = round(clamped_c - cur_c, 3)
                if abs(new_dv - raw_dv) > 1e-5:
                    d["cio_delta_db"] = new_dv
                    modified = True
            for pk in ("urllc_prb_ratio", "prb_ratio"):
                if pk in d and d[pk] is not None:
                    raw_v = safe_float(d[pk], c["urllc_prb"])
                    clamped = round(max(PRB_MIN, min(PRB_MAX, raw_v)), 3)
                    if abs(clamped - raw_v) > 1e-5:
                        d[pk] = clamped
                        modified = True

        p_cell = max(0, min(self.num_nodes - 1, safe_int(proj.get("primary_cell"), root_gt)))
        _proj_cell(p_cell, proj)
        for cid, d in iter_neighbor_adjustments(proj.get("neighbor_adjustments"), max_nodes=self.num_nodes):
            _proj_cell(cid, d)
        return proj, modified

    def edge_safety_guardrail(self, scenario: IoTScenario) -> dict[str, Any]:
        reg = scenario.meta["regime"]
        root = int(scenario.meta["root_node"])
        cur_tx = float(scenario.node_states[root]["tx_dbm"])
        target_tx = min(float(reg["max_tx_dbm"]) - 0.5, cur_tx + 3.0)
        return {
            "primary_cell": root,
            "ho_mode": reg["req_ho_mode"],
            "tx_delta_db": round(target_tx - cur_tx, 2),
            "tilt_delta_deg": 0.0,
            "cio_delta_db": -0.5,
            "urllc_prb_ratio": 0.62,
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
            cells = copy.deepcopy(scenario.node_states)
            if scenario.hop_difficulty == 1 and (root + p_idx) % 2 == 0:
                hop = 1
            else:
                hop = min(3, max(2, scenario.hop_difficulty + (p_idx % 2)))
            cells[root]["blockage_db"] = round(min(17.2, cells[root]["blockage_db"] + rng.uniform(0.3, 0.7)), 2)
            if hop >= 2:
                for nid in h1:
                    cells[nid]["blockage_db"] = 15.6
                    cells[nid]["traffic"] = round(min(0.62, max(0.56, cells[nid]["traffic"] + rng.uniform(0.02, 0.05))), 3)
                    cells[nid]["urllc_prb"] = min(cells[nid]["urllc_prb"], 0.26)
            if hop == 3:
                for nid in h2:
                    cells[nid]["blockage_db"] = 15.5
                    cells[nid]["traffic"] = round(min(0.60, max(0.55, cells[nid]["traffic"] + rng.uniform(0.02, 0.05))), 3)
                    cells[nid]["urllc_prb"] = min(cells[nid]["urllc_prb"], 0.26)
            for j in range(self.num_nodes):
                cells[j]["role"] = _role_for_cell(j, root, h1, h2, hop)
            init_m = self._compute_metrics(cells, scenario.adjacency, str(regime["req_ho_mode"]))
            for i, m in enumerate(init_m):
                cells[i]["init_sinr_db"] = m["sinr_db"]
                cells[i]["init_urllc_ms"] = m["urllc_ms"]
            sid = f"{scenario.scenario_id}_dream{p_idx}"
            out.append(self._build_scenario_from_state(sid, regime, hop, root, copy.deepcopy(scenario.adjacency), cells))
        return out
