"""Shared baseline wave accumulator, local SFT helper, and final benchmark evaluator."""

from __future__ import annotations

import gc
import json
import math
import random
from typing import Any

import numpy as np
import torch

from common.metrics_tracker import (
    GPUEnergyProfiler,
    compute_spectral_weight_drift,
    snapshot_layer_weights,
)
from core.model_wrapper import EdgeExpertLLMWrapper, compute_chunked_ce_loss
from core.sleep_trainer import DOMAINS, evaluate_scenarios_batch
from iot_domains.base import IOT_EXPERT_SYSTEM_PROMPT, BaseIoTDomainEnv, IoTScenario


class BaselineMetricsAccumulator:
    """Collects per-wave evaluation stats and builds unified summary JSON."""

    def __init__(self, method_key: str, display_name: str, sleep_budget_chains: int = 0) -> None:
        self.method_key = method_key
        self.display_name = display_name
        self.sleep_budget_chains = sleep_budget_chains
        self.wave_history: list[dict[str, Any]] = []
        self.all_eval_pass: list[float] = []
        self.all_dom_pass: dict[str, list[float]] = {d: [] for d in DOMAINS}
        self.all_hop1: list[float] = []
        self.all_hop2: list[float] = []
        self.all_hop3: list[float] = []
        self.all_rev_pass: list[float] = []
        self.all_stale: list[float] = []
        self.all_p50: list[float] = []
        self.all_p99: list[float] = []
        self.all_zero_viol: list[float] = []
        self.all_hw_safe: list[float] = []
        self.all_proj_rate: list[float] = []
        self.peak_vram_max: float = 0.0
        self.total_bytes: int = 0
        self.uploaded_bytes: int = 0
        self.etc_triggers: int = 0
        self.etc_total: int = 0

    def record_wake_traffic(self, scenarios: list[IoTScenario], upload_fraction: float = 1.0) -> None:
        for sc in scenarios:
            b = len(sc.prompt_text.encode("utf-8"))
            self.total_bytes += b
            self.uploaded_bytes += int(b * upload_fraction)
            self.etc_total += 1
            if upload_fraction > 0.0:
                self.etc_triggers += 1

    def record_wave_eval(self, wave_num: int, eval_scenarios: list[IoTScenario], eval_res: dict[str, Any]) -> None:
        self.all_eval_pass.append(eval_res["pass_rate"])
        for dom_k, dom_v in eval_res["domain_pass"].items():
            self.all_dom_pass.setdefault(dom_k, []).append(float(dom_v))
        self.all_hop1.append(eval_res["hop1_pass"])
        self.all_hop2.append(eval_res["hop2_pass"])
        self.all_hop3.append(eval_res["hop3_pass"])
        if any(sc.is_reversal_wave for sc in eval_scenarios):
            self.all_rev_pass.append(eval_res["reversal_pass"])
            self.all_stale.append(eval_res["stale_rate"])
        self.all_zero_viol.append(eval_res["online_zero_violation_rate"])
        self.all_hw_safe.append(float(eval_res.get("hw_safety_rate", 0.0)))
        self.all_proj_rate.append(float(eval_res.get("projection_rate", 0.0)))
        self.all_p50.append(eval_res["latency"]["p50_ms"])
        self.all_p99.append(eval_res["latency"]["p99_ms"])
        self.peak_vram_max = max(self.peak_vram_max, float(eval_res["peak_vram_gb"]))
        self.wave_history.append(
            {
                "wave": wave_num,
                "is_reversal_wave": any(sc.is_reversal_wave for sc in eval_scenarios),
                "domain_pass": eval_res["domain_pass"],
                "avg_pass": eval_res["pass_rate"],
                "hop1": eval_res["hop1_pass"],
                "hop2": eval_res["hop2_pass"],
                "hop3": eval_res["hop3_pass"],
                "stale_rate": eval_res["stale_rate"],
                "hw_safety_rate": float(eval_res.get("hw_safety_rate", 0.0)),
                "wake_p99_ms": eval_res["latency"]["p99_ms"],
            }
        )

    def finalize(
        self,
        rewire_res: dict[str, Any],
        oran_acc: float,
        rca_acc: float,
        mmlu_acc: float,
        ifeval_acc: float,
        spectral_drift: float,
        energy_prof: GPUEnergyProfiler,
        twin_calls: int = 0,
        offline_outage_pass: float | None = None,
        cloud_sync_waves: int | None = None,
    ) -> dict[str, Any]:
        bw_saved = 1.0 - (float(self.uploaded_bytes) / float(max(1, self.total_bytes)))
        avg_pass = round(float(np.mean(self.all_eval_pass)), 4) if self.all_eval_pass else 0.0
        sync_waves = (
            int(cloud_sync_waves)
            if cloud_sync_waves is not None
            else (len(self.wave_history) if self.uploaded_bytes > 0 else 0)
        )
        summary = {
            "telecom_oran_pass": round(float(np.mean(self.all_dom_pass.get("telecom_oran", [0.0]))), 4),
            "edge_mec_k8s_pass": round(float(np.mean(self.all_dom_pass.get("edge_mec_k8s", [0.0]))), 4),
            "industrial_microgrid_pass": round(float(np.mean(self.all_dom_pass.get("industrial_microgrid", [0.0]))), 4),
            "avg_domain_pass": avg_pass,
            "hop1_pass": round(float(np.mean(self.all_hop1)), 4) if self.all_hop1 else 0.0,
            "hop2_pass": round(float(np.mean(self.all_hop2)), 4) if self.all_hop2 else 0.0,
            "hop3_pass": round(float(np.mean(self.all_hop3)), 4) if self.all_hop3 else 0.0,
            "hop23_pass": round(float(np.mean(self.all_hop2 + self.all_hop3)), 4) if (self.all_hop2 or self.all_hop3) else 0.0,
            "reversal_pass": round(float(np.mean(self.all_rev_pass)), 4) if self.all_rev_pass else 0.0,
            "stale_rate": round(float(np.mean(self.all_stale)), 4) if self.all_stale else 0.0,
            "wake_p50_ms": round(float(np.mean(self.all_p50)), 2) if self.all_p50 else 0.0,
            "wake_p99_ms": round(float(np.mean(self.all_p99)), 2) if self.all_p99 else 0.0,
            "peak_vram_gb": round(max(self.peak_vram_max, energy_prof.peak_vram_gb), 2),
            "rewired_telecom_oran": rewire_res["domain_pass"].get("telecom_oran", 0.0),
            "rewired_edge_mec_k8s": rewire_res["domain_pass"].get("edge_mec_k8s", 0.0),
            "rewired_industrial_microgrid": rewire_res["domain_pass"].get("industrial_microgrid", 0.0),
            "rewired_pass": rewire_res["pass_rate"],
            "oranbench_acc": oran_acc,
            "iot_rca_acc": rca_acc,
            "mmlu_pro_acc": mmlu_acc,
            "ifeval_acc": ifeval_acc,
            "spectral_drift": spectral_drift,
            "audit_root_f1": 0.0,
            "audit_cascade_f1": 0.0,
            "daytime_presleep_pass": 0.0,
            "online_zero_violation_rate": round(float(np.mean(self.all_zero_viol)), 4) if self.all_zero_viol else 0.0,
            "hw_safety_rate": round(float(np.mean(self.all_hw_safe)), 4) if self.all_hw_safe else 0.0,
            "projection_rate": round(float(np.mean(self.all_proj_rate)), 4) if self.all_proj_rate else 0.0,
            "etc_trigger_rate": round(float(self.etc_triggers) / float(max(1, self.etc_total)), 4),
            "cloud_sync_waves": sync_waves,
            "offline_outage_pass": round(float(offline_outage_pass), 4) if offline_outage_pass is not None else avg_pass,
            "uplink_bw_saved_ratio": round(max(0.0, min(1.0, bw_saved)), 4),
            "twin_calls": twin_calls,
            "sleep_budget_chains": self.sleep_budget_chains,
            "energy_wh": energy_prof.energy_wh,
            "num_edge_models": 1,
        }
        return {
            "method_key": self.method_key,
            "display_name": self.display_name,
            "summary": summary,
            "wave_history": self.wave_history,
        }


def collect_wave_scenarios(
    benchmarks: dict[str, Any],
    wave_idx: int,
    split_key: str,
    domains: Sequence[str] | None = None,
) -> list[IoTScenario]:
    out: list[IoTScenario] = []
    for dom in (domains if domains is not None else DOMAINS):
        for d in benchmarks["domains"][dom][wave_idx][split_key]:
            out.append(IoTScenario.from_dict(d))
    return out


def collect_rewired_scenarios(
    benchmarks: dict[str, Any],
    domains: Sequence[str] | None = None,
) -> list[IoTScenario]:
    out: list[IoTScenario] = []
    for dom in (domains if domains is not None else DOMAINS):
        for d in benchmarks["rewired"][dom]:
            out.append(IoTScenario.from_dict(d))
    return out


def build_local_daytime_repair_pairs(
    registry: dict[str, BaseIoTDomainEnv],
    scenarios: list[IoTScenario],
) -> list[tuple[IoTScenario, str]]:
    """Standard daytime conservative rollback pairs (single-node guardrail; no 31B twin)."""
    pairs: list[tuple[IoTScenario, str]] = []
    for sc in scenarios:
        env = registry[sc.domain]
        guard = env.edge_safety_guardrail(sc)
        pairs.append((sc, json.dumps(guard, separators=(",", ":"), ensure_ascii=False)))
    return pairs


def run_final_public_and_rewire_eval(
    wrapper: EdgeExpertLLMWrapper,
    registry: dict[str, BaseIoTDomainEnv],
    benchmarks: dict[str, Any],
    mode_cfg: dict[str, Any],
    ref_snap: dict[str, torch.Tensor],
    drift_layers: list[int],
    rewired_contexts: list[str] | None = None,
    domains: Sequence[str] | None = None,
    stop_on_json: bool = True,
) -> tuple[dict[str, Any], float, float, float, float, float]:
    active_domains = list(domains) if domains is not None else list(DOMAINS)
    bs = int(mode_cfg["batch_size"])
    rewired = collect_rewired_scenarios(benchmarks, domains=active_domains)
    rewire_res = evaluate_scenarios_batch(
        wrapper,
        registry,
        rewired,
        extra_contexts=rewired_contexts,
        batch_size=bs,
        max_new_tokens=int(mode_cfg["max_new_tokens"]),
        max_input_tokens=int(mode_cfg["max_input_tokens"]),
        stop_on_json=stop_on_json,
    )
    if len(active_domains) == 1:
        dom_name = active_domains[0]
        dom_idx = DOMAINS.index(dom_name) if dom_name in DOMAINS else 0
        oran_acc = wrapper.evaluate_mcqa(benchmarks["oranbench"], batch_size=bs) if dom_name == "telecom_oran" else 0.0
        rca_acc = wrapper.evaluate_mcqa(benchmarks["iot_rca_audit"][dom_idx::3], batch_size=bs)
        mmlu_acc = wrapper.evaluate_mcqa(benchmarks["mmlu_pro"][dom_idx::3], batch_size=bs)
        ifeval_acc = wrapper.evaluate_ifeval(benchmarks["ifeval"][dom_idx::3], batch_size=max(4, bs // 2))
    else:
        oran_acc = wrapper.evaluate_mcqa(benchmarks["oranbench"], batch_size=bs)
        rca_acc = wrapper.evaluate_mcqa(benchmarks["iot_rca_audit"], batch_size=bs)
        mmlu_acc = wrapper.evaluate_mcqa(benchmarks["mmlu_pro"], batch_size=bs)
        ifeval_acc = wrapper.evaluate_ifeval(benchmarks["ifeval"], batch_size=max(4, bs // 2))
    drift = compute_spectral_weight_drift(wrapper.model, ref_snap, drift_layers)
    return rewire_res, oran_acc, rca_acc, mmlu_acc, ifeval_acc, drift


def sft_step_on_pairs(
    wrapper: EdgeExpertLLMWrapper,
    pairs: list[tuple[IoTScenario, str]],
    optimizer: torch.optim.Optimizer,
    rng: random.Random,
    epochs: int = 2,
    batch_size: int = 2,
    max_len: int = 1792,
    chunk_size: int = 256,
    extra_loss_fn: Any = None,
    min_steps: int = 20,
) -> None:
    if not pairs:
        return
    batches_per_ep = max(1, math.ceil(len(pairs) / float(max(1, batch_size))))
    eff_epochs = max(epochs, min(8, math.ceil(min_steps / float(batches_per_ep))))
    old_pad = wrapper.tokenizer.padding_side
    wrapper.tokenizer.padding_side = "right"
    wrapper.model.enable_input_require_grads()
    wrapper.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    wrapper.model.train()
    try:
        for _ in range(eff_epochs):
            idxs = list(range(len(pairs)))
            rng.shuffle(idxs)
            for st in range(0, len(idxs), batch_size):
                b = [pairs[i] for i in idxs[st : st + batch_size]]
                inp, amask, lbls, _ = wrapper.collate_sft_batch(
                    [s.prompt_text for s, _ in b],
                    [t for _, t in b],
                    system_prompt=IOT_EXPERT_SYSTEM_PROMPT,
                    max_len=max_len,
                )
                loss, _ = compute_chunked_ce_loss(wrapper.model, inp, amask, lbls, chunk_size=chunk_size)
                if extra_loss_fn is not None:
                    loss = loss + extra_loss_fn()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in wrapper.model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
    finally:
        wrapper.model.gradient_checkpointing_disable()
        wrapper.model.eval()
        wrapper.tokenizer.padding_side = old_pad
