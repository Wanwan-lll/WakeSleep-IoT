"""Classical Control, Pure-GNN Numerical Policy, and Cloud-31B Direct Control Baselines."""

from __future__ import annotations

import gc
import json
import math
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines.common_eval import (
    BaselineMetricsAccumulator,
    collect_rewired_scenarios,
    collect_wave_scenarios,
)
from common.env_resolver import resolve_model_path, strip_thinking
from common.metrics_tracker import GPUEnergyProfiler, LatencyTracker, aggregate_per_domain_runs
from core.cloud_teacher_rollout import CloudTeacherTwinEngine, interleave_scenarios_by_domain
from core.graph_prefix import NODE_FEAT_DIM, TopologyGraphLayer, extract_scenario_graph_tensors
from core.model_wrapper import EdgeExpertLLMWrapper, MCQA_SYSTEM_PROMPT
from core.sleep_trainer import DOMAINS
from iot_domains.base import (
    IOT_EXPERT_SYSTEM_PROMPT,
    BaseIoTDomainEnv,
    IoTScenario,
    extract_json_action,
    iter_neighbor_adjustments,
    safe_float,
    safe_int,
)
from iot_domains.benchmark_loader import build_domain_registry
from iot_domains.public_verifiers import evaluate_mcqa_item, format_mcqa_prompt, verify_ifeval_item


def _eval_guardrail_batch(
    registry: dict[str, BaseIoTDomainEnv],
    scenarios: list[IoTScenario],
) -> dict[str, Any]:
    tracker = LatencyTracker()
    by_dom: dict[str, list[int]] = {}
    by_hop: dict[int, list[int]] = {1: [], 2: [], 3: []}
    rev_p, rev_s, hw_safe, zero_viol = [], [], [], []
    for sc in scenarios:
        env = registry[sc.domain]
        t0 = time.perf_counter()
        act = env.edge_safety_guardrail(sc)
        tracker.add((time.perf_counter() - t0) * 1000.0)
        ver = env.verify_action(sc, act)
        p_i = int(ver.passed)
        by_dom.setdefault(sc.domain, []).append(p_i)
        by_hop.setdefault(sc.hop_difficulty, []).append(p_i)
        if sc.is_reversal_wave:
            rev_p.append(p_i)
            rev_s.append(int(ver.is_stale_policy))
        hw_safe.append(int(not ver.hw_envelope_violated))
        zero_viol.append(p_i)

    def _m(xs: list[int]) -> float:
        return round(float(np.mean(xs)), 4) if xs else 0.0

    return {
        "pass_rate": _m(zero_viol),
        "hop1_pass": _m(by_hop[1]),
        "hop2_pass": _m(by_hop[2]),
        "hop3_pass": _m(by_hop[3]),
        "hop23_pass": _m(by_hop[2] + by_hop[3]),
        "reversal_pass": _m(rev_p),
        "stale_rate": _m(rev_s),
        "online_zero_violation_rate": _m(zero_viol),
        "hw_safety_rate": _m(hw_safe),
        "projection_rate": 0.0,
        "domain_pass": {d: _m(v) for d, v in by_dom.items()},
        "latency": tracker.summary(),
        "peak_vram_gb": 0.0,
    }


def run_local_rule_guardrail(
    cfg: dict[str, Any],
    benchmarks: dict[str, Any],
    mode: str,
    method_key: str = "local_rule_guardrail",
    display_name: str = "Local Rule Guardrail",
) -> dict[str, Any]:
    """Deterministic single-node heuristic controller (0 VRAM, <1ms, blind to multi-hop coupling)."""
    mode_cfg = cfg["modes"][mode]
    num_waves = int(mode_cfg["num_waves"])
    registry = build_domain_registry()
    acc = BaselineMetricsAccumulator(method_key, display_name, sleep_budget_chains=0)

    with GPUEnergyProfiler() as energy_prof:
        for w_idx in range(num_waves):
            wake_sc = collect_wave_scenarios(benchmarks, w_idx, "wake_scenarios")
            acc.record_wake_traffic(wake_sc, upload_fraction=0.0)
            eval_sc = collect_wave_scenarios(benchmarks, w_idx, "eval_scenarios")
            eval_res = _eval_guardrail_batch(registry, eval_sc)
            acc.record_wave_eval(w_idx + 1, eval_sc, eval_res)

        rewire_res = _eval_guardrail_batch(registry, collect_rewired_scenarios(benchmarks))

    energy_prof.peak_vram_gb = 0.0
    return acc.finalize(
        rewire_res,
        oran_acc=0.0,
        rca_acc=0.0,
        mmlu_acc=0.0,
        ifeval_acc=0.0,
        spectral_drift=0.0,
        energy_prof=energy_prof,
        twin_calls=0,
        offline_outage_pass=None,
        cloud_sync_waves=0,
    )


class PureGNNController(nn.Module):
    """Lightweight (~0.5M param) pure numerical GNN policy controller without an LLM backbone."""

    def __init__(self, d_g: int = 128, num_heads: int = 4, max_nodes: int = 12) -> None:
        super().__init__()
        self.d_g = d_g
        self.max_nodes = max_nodes
        self.feat_in = nn.Sequential(
            nn.Linear(NODE_FEAT_DIM, d_g, bias=True),
            nn.SiLU(),
            nn.Linear(d_g, d_g, bias=True),
        )
        self.node_id_emb = nn.Embedding(max_nodes, d_g)
        self.layers = nn.ModuleList(
            [
                TopologyGraphLayer(d_g=d_g, num_heads=num_heads, ablate_topology_mask=False),
                TopologyGraphLayer(d_g=d_g, num_heads=num_heads, ablate_topology_mask=False),
            ]
        )
        self.primary_head = nn.Linear(d_g, 1, bias=True)
        self.head_oran = nn.Linear(d_g, 4, bias=True)
        self.head_mec = nn.Linear(d_g, 4, bias=True)
        self.head_grid = nn.Linear(d_g, 4, bias=True)

    def forward(
        self,
        feats: torch.Tensor,
        adj: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, n_max, _ = feats.shape
        node_ids = torch.arange(n_max, device=feats.device).unsqueeze(0).expand(bsz, n_max)
        h = self.feat_in(feats) + self.node_id_emb(node_ids)
        for layer in self.layers:
            h = layer(h, adj, valid_mask)
        p_logits = self.primary_head(h).squeeze(-1).masked_fill(~valid_mask, -1e4)
        return p_logits, self.head_oran(h), self.head_mec(h), self.head_grid(h)


def _node_ctrl_to_norm_vec(domain: str, base_st: dict[str, Any], d: dict[str, Any]) -> list[float]:
    if domain == "telecom_oran":
        tx = safe_float(d.get("tx_dbm"), float(base_st["tx_dbm"]) + safe_float(d.get("tx_delta_db"), 0.0))
        tilt = safe_float(d.get("tilt_deg"), float(base_st["tilt_deg"]) + safe_float(d.get("tilt_delta_deg"), 0.0))
        cio = safe_float(d.get("cio_db"), float(base_st["cio_db"]) + safe_float(d.get("cio_delta_db"), 0.0))
        prb = safe_float(d.get("urllc_prb_ratio", d.get("prb_ratio")), float(base_st["urllc_prb"]))
        return [tx / 40.0, tilt / 14.0, cio / 6.0, prb]
    if domain == "edge_mec_k8s":
        rep = float(safe_int(d.get("replicas"), int(base_st["replicas"])))
        mem = safe_float(d.get("mem_limit_gi", d.get("mem_gi")), float(base_st["mem_gi"]))
        bat = float(safe_int(d.get("micro_batch", d.get("batch")), int(base_st["micro_batch"])))
        zst = float(safe_int(d.get("zstd_level", d.get("zstd")), int(base_st["zstd_level"])))
        return [rep / 12.0, mem / 8.0, bat / 128.0, zst / 9.0]
    # industrial_microgrid
    bp = safe_float(d.get("bess_p_kw", d.get("bess_p")), float(base_st["bess_p_kw"]))
    iq = safe_float(d.get("inv_q_kvar", d.get("inv_q")), float(base_st["inv_q_kvar"]))
    pc = safe_float(d.get("pv_curtail_pct", d.get("pv_curtail")), float(base_st["pv_curtail_pct"]))
    ev = safe_float(d.get("ev_dr_cap_kw", d.get("ev_dr_cap")), float(base_st["ev_dr_cap_kw"]))
    return [bp / 250.0, iq / 180.0, pc / 80.0, ev / 300.0]


def _norm_vec_to_node_dict(domain: str, base_st: dict[str, Any], vec: list[float]) -> dict[str, Any]:
    if domain == "telecom_oran":
        tx = max(18.0, min(38.0, vec[0] * 40.0))
        tilt = max(2.0, min(14.0, vec[1] * 14.0))
        cio = max(-6.0, min(6.0, vec[2] * 6.0))
        prb = max(0.15, min(0.75, vec[3]))
        return {
            "tx_delta_db": round(tx - float(base_st["tx_dbm"]), 2),
            "tilt_delta_deg": round(tilt - float(base_st["tilt_deg"]), 2),
            "cio_delta_db": round(cio - float(base_st["cio_db"]), 2),
            "urllc_prb_ratio": round(prb, 3),
        }
    if domain == "edge_mec_k8s":
        return {
            "replicas": max(1, min(12, int(round(vec[0] * 12.0)))),
            "mem_limit_gi": round(max(1.0, min(8.0, vec[1] * 8.0)), 2),
            "micro_batch": max(8, min(128, int(round(vec[2] * 128.0)))),
            "zstd_level": max(1, min(9, int(round(vec[3] * 9.0)))),
        }
    return {
        "bess_p_kw": round(max(-250.0, min(250.0, vec[0] * 250.0)), 1),
        "inv_q_kvar": round(max(-180.0, min(180.0, vec[1] * 180.0)), 1),
        "pv_curtail_pct": round(max(0.0, min(80.0, vec[2] * 80.0)), 1),
        "ev_dr_cap_kw": round(max(40.0, min(300.0, vec[3] * 300.0)), 1),
    }


def _decode_pure_gnn_action(
    sc: IoTScenario,
    p_node: int,
    ctrl_vecs: np.ndarray,
    sens_adj: np.ndarray,
    locked_modes: dict[str, str],
) -> dict[str, Any]:
    n = sc.num_nodes
    p_node = max(0, min(n - 1, p_node))
    main = _norm_vec_to_node_dict(sc.domain, sc.node_states[p_node], ctrl_vecs[p_node].tolist())
    # Select top-2 highest-sensitivity neighbors along topology graph A~(s_t)
    nbrs = sorted(
        [(float(sens_adj[p_node, j]), j) for j in range(n) if j != p_node and sens_adj[p_node, j] > 1e-4],
        reverse=True,
    )[:2]
    nbr_dict = {str(j): _norm_vec_to_node_dict(sc.domain, sc.node_states[j], ctrl_vecs[j].tolist()) for _, j in nbrs}
    main["neighbor_adjustments"] = nbr_dict

    if sc.domain == "telecom_oran":
        main["primary_cell"] = p_node
        main["ho_mode"] = locked_modes["telecom_oran"]
    elif sc.domain == "edge_mec_k8s":
        main["primary_service"] = p_node
        main["tls_routing"] = locked_modes["edge_mec_k8s"]
    else:
        main["primary_bus"] = p_node
        main["pcc_mode"] = locked_modes["industrial_microgrid"]
    return main


def _eval_pure_gnn_batch(
    model: PureGNNController,
    registry: dict[str, BaseIoTDomainEnv],
    scenarios: list[IoTScenario],
    locked_modes: dict[str, str],
    device: str,
    max_nodes: int = 12,
    batch_size: int = 16,
) -> dict[str, Any]:
    model.eval()
    tracker = LatencyTracker()
    by_dom: dict[str, list[int]] = {}
    by_hop: dict[int, list[int]] = {1: [], 2: [], 3: []}
    rev_p, rev_s, hw_safe, zero_viol = [], [], [], []
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode():
        for st in range(0, len(scenarios), batch_size):
            chunk = scenarios[st : st + batch_size]
            feats, adj_t, v_mask = extract_scenario_graph_tensors(
                chunk, max_nodes=max_nodes, use_physics_sensitivity=True, mask_regime_features=True
            )
            feats_d = feats.to(device)
            adj_d = adj_t.to(device)
            vm_d = v_mask.to(device)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            p_logits, c_oran, c_mec, c_grid = model(feats_d, adj_d, vm_d)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(chunk))
            p_np = torch.argmax(p_logits, dim=-1).cpu().numpy()
            oran_np = c_oran.cpu().numpy()
            mec_np = c_mec.cpu().numpy()
            grid_np = c_grid.cpu().numpy()
            adj_np = adj_t.numpy()

            for bi, sc in enumerate(chunk):
                tracker.add(ms)
                ctrl = oran_np[bi] if sc.domain == "telecom_oran" else (mec_np[bi] if sc.domain == "edge_mec_k8s" else grid_np[bi])
                act = _decode_pure_gnn_action(sc, int(p_np[bi]), ctrl, adj_np[bi], locked_modes)
                ver = registry[sc.domain].verify_action(sc, act)
                p_i = int(ver.passed)
                by_dom.setdefault(sc.domain, []).append(p_i)
                by_hop.setdefault(sc.hop_difficulty, []).append(p_i)
                if sc.is_reversal_wave:
                    rev_p.append(p_i)
                    rev_s.append(int(ver.is_stale_policy))
                hw_safe.append(int(not ver.hw_envelope_violated))
                zero_viol.append(p_i)

    peak_vram = round(float(torch.cuda.max_memory_allocated()) / (1024**3), 2) if torch.cuda.is_available() else 0.0

    def _m(xs: list[int]) -> float:
        return round(float(np.mean(xs)), 4) if xs else 0.0

    return {
        "pass_rate": _m(zero_viol),
        "hop1_pass": _m(by_hop[1]),
        "hop2_pass": _m(by_hop[2]),
        "hop3_pass": _m(by_hop[3]),
        "hop23_pass": _m(by_hop[2] + by_hop[3]),
        "reversal_pass": _m(rev_p),
        "stale_rate": _m(rev_s),
        "online_zero_violation_rate": _m(zero_viol),
        "hw_safety_rate": _m(hw_safe),
        "projection_rate": 0.0,
        "domain_pass": {d: _m(v) for d, v in by_dom.items()},
        "latency": tracker.summary(),
        "peak_vram_gb": peak_vram,
    }


def run_pure_gnn_policy(
    cfg: dict[str, Any],
    benchmarks: dict[str, Any],
    mode: str,
    method_key: str = "pure_gnn_policy",
    display_name: str = "Pure-GNN Numerical Policy",
    teacher_url: str | None = None,
    device: str = "cuda:0",
    per_domain_deploy: bool = False,
    domains_subset: list[str] | None = None,
    sleep_budget_override: int | None = None,
) -> dict[str, Any]:
    """Pure numerical 2-layer GNN controller (~0.5M params, no LLM text/regime parser)."""
    if per_domain_deploy and domains_subset is None:
        total_budget = int(sleep_budget_override or cfg["modes"][mode]["sleep_budget_chains"])
        per_dom_budget = max(4, math.ceil(total_budget / float(len(DOMAINS))))
        sub_runs = [
            run_pure_gnn_policy(
                cfg=cfg,
                benchmarks=benchmarks,
                mode=mode,
                method_key=f"{method_key}_{dom}",
                display_name=f"{display_name} [{dom}]",
                teacher_url=teacher_url,
                device=device,
                per_domain_deploy=False,
                domains_subset=[dom],
                sleep_budget_override=per_dom_budget,
            )
            for dom in DOMAINS
        ]
        return aggregate_per_domain_runs(sub_runs, display_name, method_key)

    active_domains = list(domains_subset) if domains_subset is not None else list(DOMAINS)
    mode_cfg = cfg["modes"][mode]
    arch_cfg = cfg["arch"]
    seed = int(cfg.get("seed", 2026))
    rng = random.Random(seed + 707)
    num_waves = int(mode_cfg["num_waves"])
    sleep_budget = int(sleep_budget_override or mode_cfg["sleep_budget_chains"])
    max_nodes = int(arch_cfg["max_nodes"])
    batch_size = int(mode_cfg["batch_size"])
    dev = device if torch.cuda.is_available() else "cpu"

    registry = build_domain_registry()
    teacher = CloudTeacherTwinEngine(cfg, mode=mode, teacher_url=teacher_url)
    gnn = PureGNNController(d_g=128, num_heads=4, max_nodes=max_nodes).to(dev)
    optimizer = torch.optim.AdamW(gnn.parameters(), lr=2.0e-3, weight_decay=1e-4)

    # Non-LLM numerical controller freezes discrete operating mode to Wave-1 schema
    locked_modes = {
        "telecom_oran": str(benchmarks["domains"]["telecom_oran"][0]["regime"]["req_ho_mode"]),
        "edge_mec_k8s": str(benchmarks["domains"]["edge_mec_k8s"][0]["regime"]["req_tls"]),
        "industrial_microgrid": str(benchmarks["domains"]["industrial_microgrid"][0]["regime"]["req_pcc"]),
    }

    acc = BaselineMetricsAccumulator(method_key, display_name, sleep_budget_chains=sleep_budget)
    replay_bank: list[tuple[IoTScenario, dict[str, Any]]] = []

    with GPUEnergyProfiler() as energy_prof:
        for w_idx in range(num_waves):
            wake_sc = collect_wave_scenarios(benchmarks, w_idx, "wake_scenarios", domains=active_domains)
            acc.record_wake_traffic(wake_sc, upload_fraction=0.35)

            pool: list[IoTScenario] = []
            for sc in interleave_scenarios_by_domain(wake_sc):
                pool.append(sc)
                pool.extend(registry[sc.domain].synthesize_sleep_perturbations(sc, sc.meta["regime"], rng, k=1))
            pool = interleave_scenarios_by_domain(pool)[:sleep_budget]

            train_samples: list[tuple[IoTScenario, dict[str, Any]]] = []
            try:
                chains = teacher.generate_batch_chains(registry, pool, progress_every=6)
            except Exception:  # noqa: BLE001
                chains = []
            for idx_p, sc in enumerate(pool):
                act_dict: dict[str, Any] = {}
                ch = chains[idx_p] if idx_p < len(chains) else {}
                if ch.get("passed") and ch.get("action_json"):
                    act_dict = json.loads(ch["action_json"])
                elif not chains:
                    act_dict = registry[sc.domain].edge_safety_guardrail(sc)
                if act_dict:
                    train_samples.append((sc, act_dict))

            mix = list(train_samples) + (rng.sample(replay_bank, min(6, len(replay_bank))) if replay_bank else [])
            if mix:
                gnn.train()
                for _ep in range(18):
                    rng.shuffle(mix)
                    for st in range(0, len(mix), 4):
                        b_items = mix[st : st + 4]
                        b_sc = [s for s, _ in b_items]
                        feats, adj_t, v_mask = extract_scenario_graph_tensors(
                            b_sc, max_nodes=max_nodes, use_physics_sensitivity=True, mask_regime_features=True
                        )
                        bsz = len(b_sc)
                        p_gold = torch.zeros(bsz, dtype=torch.long, device=dev)
                        t_vec = torch.zeros((bsz, max_nodes, 4), dtype=torch.float32, device=dev)
                        t_mask = torch.zeros((bsz, max_nodes), dtype=torch.float32, device=dev)
                        dom_ids = torch.zeros(bsz, dtype=torch.long, device=dev)

                        for bi, (sc, ad) in enumerate(b_items):
                            n = sc.num_nodes
                            if sc.domain == "telecom_oran":
                                dom_ids[bi] = 0
                                pn = max(0, min(n - 1, safe_int(ad.get("primary_cell"), sc.gt_root_nodes[0])))
                            elif sc.domain == "edge_mec_k8s":
                                dom_ids[bi] = 1
                                pn = max(0, min(n - 1, safe_int(ad.get("primary_service"), sc.gt_root_nodes[0])))
                            else:
                                dom_ids[bi] = 2
                                pn = max(0, min(n - 1, safe_int(ad.get("primary_bus"), sc.gt_root_nodes[0])))
                            p_gold[bi] = pn
                            t_vec[bi, pn] = torch.tensor(
                                _node_ctrl_to_norm_vec(sc.domain, sc.node_states[pn], ad), device=dev
                            )
                            t_mask[bi, pn] = 1.0
                            for nid, nd in iter_neighbor_adjustments(ad.get("neighbor_adjustments"), max_nodes=n):
                                t_vec[bi, nid] = torch.tensor(
                                    _node_ctrl_to_norm_vec(sc.domain, sc.node_states[nid], nd), device=dev
                                )
                                t_mask[bi, nid] = 1.0

                        p_logits, c_oran, c_mec, c_grid = gnn(feats.to(dev), adj_t.to(dev), v_mask.to(dev))
                        ce_p = F.cross_entropy(p_logits, p_gold)
                        pred_c = torch.zeros_like(t_vec)
                        for bi in range(bsz):
                            pred_c[bi] = c_oran[bi] if dom_ids[bi] == 0 else (c_mec[bi] if dom_ids[bi] == 1 else c_grid[bi])
                        reg_l = (
                            F.smooth_l1_loss(pred_c, t_vec, reduction="none").mean(dim=-1) * t_mask
                        ).sum() / t_mask.sum().clamp(min=1.0)
                        loss = ce_p + 4.0 * reg_l
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        optimizer.step()

                replay_bank.extend(train_samples[:6])
                replay_bank = replay_bank[-48:]

            eval_sc = collect_wave_scenarios(benchmarks, w_idx, "eval_scenarios", domains=active_domains)
            eval_res = _eval_pure_gnn_batch(gnn, registry, eval_sc, locked_modes, dev, max_nodes, batch_size)
            acc.record_wave_eval(w_idx + 1, eval_sc, eval_res)

        rewire_res = _eval_pure_gnn_batch(
            gnn,
            registry,
            collect_rewired_scenarios(benchmarks, domains=active_domains),
            locked_modes,
            dev,
            max_nodes,
            batch_size,
        )

    del gnn
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return acc.finalize(
        rewire_res,
        oran_acc=0.0,
        rca_acc=0.0,
        mmlu_acc=0.0,
        ifeval_acc=0.0,
        spectral_drift=0.0,
        energy_prof=energy_prof,
        twin_calls=int(teacher.twin_calls),
        offline_outage_pass=None,
    )


class _CloudDirectClient:
    """Direct WAN HTTP client to Cloud-31B vLLM (session.trust_env=False) with Qwen3-8B fallback."""

    def __init__(self, cfg: dict[str, Any], teacher_url: str | None, device: str) -> None:
        t_cfg = cfg.get("teacher", {})
        port = int(t_cfg.get("port", 8025))
        self.url = teacher_url or f"http://127.0.0.1:{port}/v1/chat/completions"
        self.served_name = str(t_cfg.get("served_name", "cloud-teacher-31b"))
        self.max_concurrency = max(1, int(t_cfg.get("max_concurrency", 8)))
        self.wan_rtt_ms = float(cfg.get("arch", {}).get("wan_rtt_ms", 120.0))
        self.cfg = cfg
        self.device = device
        self._lock = threading.Lock()
        self._gpu_lock = threading.Lock()
        self._tls = threading.local()
        self._supports_thinking_kw = True
        self._http_alive = self.url.startswith("http")
        self._fallback_wrapper: EdgeExpertLLMWrapper | None = None

    def _get_session(self) -> requests.Session:
        sess = getattr(self._tls, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.trust_env = False
            self._tls.session = sess
        return sess

    def _ensure_fallback(self) -> EdgeExpertLLMWrapper:
        if self._fallback_wrapper is None:
            self._fallback_wrapper = EdgeExpertLLMWrapper(resolve_model_path("qwen3_8b", cfg=self.cfg), device=self.device)
        return self._fallback_wrapper

    def query(self, system_prompt: str, user_prompt: str, max_tokens: int = 256) -> tuple[str, float]:
        with self._lock:
            try_http = self._http_alive
            use_think = self._supports_thinking_kw
        if try_http:
            sess = self._get_session()
            msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
            payload: dict[str, Any] = {
                "model": self.served_name,
                "messages": msgs,
                "temperature": 0.0,
                "max_tokens": max_tokens,
            }
            if use_think:
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            try:
                t0 = time.perf_counter()
                resp = sess.post(self.url, json=payload, timeout=180)
                if resp.status_code == 400 and "chat_template_kwargs" in payload:
                    with self._lock:
                        self._supports_thinking_kw = False
                    payload.pop("chat_template_kwargs", None)
                    t0 = time.perf_counter()
                    resp = sess.post(self.url, json=payload, timeout=180)
                resp.raise_for_status()
                ms = (time.perf_counter() - t0) * 1000.0 + self.wan_rtt_ms
                txt = strip_thinking(str(resp.json()["choices"][0]["message"]["content"]))
                return txt, ms
            except Exception:  # noqa: BLE001
                with self._lock:
                    self._http_alive = False

        with self._gpu_lock:
            fb = self._ensure_fallback()
            t0 = time.perf_counter()
            outs = fb.generate_texts_batched([user_prompt], system_prompt=system_prompt, batch_size=1, max_new_tokens=max_tokens)
            ms = (time.perf_counter() - t0) * 1000.0 + self.wan_rtt_ms
        return (outs[0] if outs else ""), ms

    def release(self) -> None:
        if self._fallback_wrapper is not None:
            self._fallback_wrapper.release()
            self._fallback_wrapper = None


def _eval_cloud_direct_batch(
    client: _CloudDirectClient,
    registry: dict[str, BaseIoTDomainEnv],
    scenarios: list[IoTScenario],
    max_tokens: int = 384,
) -> dict[str, Any]:
    tracker = LatencyTracker()
    by_dom: dict[str, list[int]] = {}
    by_hop: dict[int, list[int]] = {1: [], 2: [], 3: []}
    rev_p, rev_s, hw_safe, zero_viol = [], [], [], []
    sys_prompt = (
        f"{IOT_EXPERT_SYSTEM_PROMPT} "
        "Output ONLY a single-line compact JSON object matching Required Output JSON Schema with zero markdown or prose."
    )
    for sc in scenarios:
        raw, ms = client.query(sys_prompt, sc.prompt_text, max_tokens=max_tokens)
        tracker.add(ms)
        act = extract_json_action(raw)
        ver = registry[sc.domain].verify_action(sc, act)
        p_i = int(ver.passed)
        by_dom.setdefault(sc.domain, []).append(p_i)
        by_hop.setdefault(sc.hop_difficulty, []).append(p_i)
        if sc.is_reversal_wave:
            rev_p.append(p_i)
            rev_s.append(int(ver.is_stale_policy))
        hw_safe.append(int(bool(act) and (not ver.hw_envelope_violated)))
        zero_viol.append(p_i)

    def _m(xs: list[int]) -> float:
        return round(float(np.mean(xs)), 4) if xs else 0.0

    return {
        "pass_rate": _m(zero_viol),
        "hop1_pass": _m(by_hop[1]),
        "hop2_pass": _m(by_hop[2]),
        "hop3_pass": _m(by_hop[3]),
        "hop23_pass": _m(by_hop[2] + by_hop[3]),
        "reversal_pass": _m(rev_p),
        "stale_rate": _m(rev_s),
        "online_zero_violation_rate": _m(zero_viol),
        "hw_safety_rate": _m(hw_safe),
        "projection_rate": 0.0,
        "domain_pass": {d: _m(v) for d, v in by_dom.items()},
        "latency": tracker.summary(),
        "peak_vram_gb": 0.0,
    }


def run_cloud31b_direct(
    cfg: dict[str, Any],
    benchmarks: dict[str, Any],
    mode: str,
    method_key: str = "cloud31b_direct",
    display_name: str = "Cloud-31B Direct (Sync WAN)",
    teacher_url: str | None = None,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Synchronous Cloud-31B offloading upper bound (100% uplink traffic, 0% outage availability)."""
    mode_cfg = cfg["modes"][mode]
    num_waves = int(mode_cfg["num_waves"])
    registry = build_domain_registry()
    client = _CloudDirectClient(cfg, teacher_url=teacher_url, device=device)
    acc = BaselineMetricsAccumulator(method_key, display_name, sleep_budget_chains=0)

    with GPUEnergyProfiler() as energy_prof:
        for w_idx in range(num_waves):
            wake_sc = collect_wave_scenarios(benchmarks, w_idx, "wake_scenarios")
            acc.record_wake_traffic(wake_sc, upload_fraction=1.0)
            eval_sc = collect_wave_scenarios(benchmarks, w_idx, "eval_scenarios")
            eval_res = _eval_cloud_direct_batch(client, registry, eval_sc, max_tokens=384)
            acc.record_wave_eval(w_idx + 1, eval_sc, eval_res)

        rewire_res = _eval_cloud_direct_batch(client, registry, collect_rewired_scenarios(benchmarks), max_tokens=384)

        def _eval_mcqa_cloud(items: list[dict[str, Any]]) -> float:
            if not items:
                return 0.0
            if client._http_alive and client.max_concurrency > 1:
                with ThreadPoolExecutor(max_workers=min(client.max_concurrency, len(items))) as pool:
                    ans_list = list(
                        pool.map(
                            lambda it: client.query(MCQA_SYSTEM_PROMPT, format_mcqa_prompt(it), max_tokens=16)[0],
                            items,
                        )
                    )
            else:
                ans_list = [
                    client.query(MCQA_SYSTEM_PROMPT, format_mcqa_prompt(it), max_tokens=16)[0]
                    for it in items
                ]
            ok = sum(int(evaluate_mcqa_item(it, ans)) for it, ans in zip(items, ans_list))
            return round(float(ok) / float(len(items)), 4)

        def _eval_ifeval_cloud(items: list[dict[str, Any]]) -> float:
            if not items:
                return 0.0
            if client._http_alive and client.max_concurrency > 1:
                with ThreadPoolExecutor(max_workers=min(client.max_concurrency, len(items))) as pool:
                    ans_list = list(
                        pool.map(
                            lambda it: client.query("You are a helpful assistant.", str(it["prompt"]), max_tokens=256)[0],
                            items,
                        )
                    )
            else:
                ans_list = [
                    client.query("You are a helpful assistant.", str(it["prompt"]), max_tokens=256)[0]
                    for it in items
                ]
            ok = sum(int(verify_ifeval_item(it, ans)["prompt_strict_pass"]) for it, ans in zip(items, ans_list))
            return round(float(ok) / float(len(items)), 4)

        oran_acc = _eval_mcqa_cloud(benchmarks["oranbench"])
        rca_acc = _eval_mcqa_cloud(benchmarks["iot_rca_audit"])
        mmlu_acc = _eval_mcqa_cloud(benchmarks["mmlu_pro"])
        ifeval_acc = _eval_ifeval_cloud(benchmarks["ifeval"])

    client.release()
    energy_prof.peak_vram_gb = 0.0
    gc.collect()
    return acc.finalize(
        rewire_res,
        oran_acc=oran_acc,
        rca_acc=rca_acc,
        mmlu_acc=mmlu_acc,
        ifeval_acc=ifeval_acc,
        spectral_drift=0.0,
        energy_prof=energy_prof,
        twin_calls=0,
        offline_outage_pass=0.0,
        cloud_sync_waves=num_waves,
    )
