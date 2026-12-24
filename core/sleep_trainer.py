"""Unified Multi-Domain Cloud-Edge Wake-Sleep Trainer & Evaluation Harness (iotj_v1.2)."""

from __future__ import annotations

import gc
import math
import random
import time
from typing import Any

import numpy as np
import torch

from common.env_resolver import resolve_model_path
from common.metrics_tracker import (
    GPUEnergyProfiler,
    aggregate_per_domain_runs,
    compute_multilabel_f1,
    compute_spectral_weight_drift,
    snapshot_layer_weights,
)
from core.cloud_teacher_rollout import CloudTeacherTwinEngine, interleave_scenarios_by_domain
from core.graph_prefix import GraphToTokenPrefixEncoder
from core.model_wrapper import EdgeExpertLLMWrapper, compute_chunked_ce_loss
from core.nullspace_consolidator import (
    PersistentFastPolicyLoRALinear,
    attach_persistent_fast_policy_loras,
    attach_temp_slow_physics_loras,
    compute_nullspace_projectors,
    fold_and_unwrap_loras,
    reset_fast_policy_loras,
)
from iot_domains.base import IOT_EXPERT_SYSTEM_PROMPT, BaseIoTDomainEnv, IoTScenario, extract_json_action
from iot_domains.benchmark_loader import DEFAULT_DISJOINT_ANCHOR_PROMPTS, build_domain_registry

DOMAINS = ("telecom_oran", "edge_mec_k8s", "industrial_microgrid")


def evaluate_scenarios_batch(
    wrapper: EdgeExpertLLMWrapper,
    registry: dict[str, BaseIoTDomainEnv],
    scenarios: list[IoTScenario],
    extra_contexts: list[str] | None = None,
    batch_size: int = 16,
    max_new_tokens: int = 128,
    max_input_tokens: int = 2048,
    max_nodes: int = 12,
    use_safe_projection: bool = False,
    stop_on_json: bool = True,
) -> dict[str, Any]:
    """Evaluate a batch of multi-domain IoT scenarios and return granular control & probe metrics."""
    if not scenarios:
        return {
            "pass_rate": 0.0,
            "hop1_pass": 0.0,
            "hop2_pass": 0.0,
            "hop3_pass": 0.0,
            "hop23_pass": 0.0,
            "reversal_pass": 0.0,
            "stale_rate": 0.0,
            "audit_root_f1": 0.0,
            "audit_cascade_f1": 0.0,
            "online_zero_violation_rate": 0.0,
            "hw_safety_rate": 1.0,
            "projection_rate": 0.0,
            "projection_ms": 0.0,
            "domain_pass": {},
            "latency": {"mean_ms": 0.0, "p50_ms": 0.0, "p99_ms": 0.0, "count": 0},
            "peak_vram_gb": 0.0,
            "records": [],
        }

    out = wrapper.generate_wake_actions(
        scenarios,
        extra_contexts=extra_contexts,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        max_input_tokens=max_input_tokens,
        max_nodes=max_nodes,
        stop_on_json=stop_on_json,
    )

    records: list[dict[str, Any]] = []
    by_domain: dict[str, list[int]] = {}
    by_hop: dict[int, list[int]] = {1: [], 2: [], 3: []}
    rev_pass: list[int] = []
    rev_stale: list[int] = []
    root_pred_sets, root_gold_sets = [], []
    casc_pred_sets, casc_gold_sets = [], []
    guard_safe_flags: list[int] = []
    hw_safe_flags: list[int] = []
    proj_flags: list[int] = []
    proj_times_ms: list[float] = []

    for idx, sc in enumerate(scenarios):
        env = registry[sc.domain]
        raw_txt = out["texts"][idx]
        act = extract_json_action(raw_txt)
        was_proj = False
        if use_safe_projection and act:
            t_p0 = time.perf_counter()
            act, was_proj = env.project_action_envelope(sc, act)
            proj_times_ms.append((time.perf_counter() - t_p0) * 1000.0)
        proj_flags.append(int(was_proj))
        ver = env.verify_action(sc, act)
        hw_safe_flags.append(int(not ver.hw_envelope_violated))

        if ver.passed:
            guard_safe_flags.append(1)
        else:
            guard_act = env.edge_safety_guardrail(sc)
            guard_ver = env.verify_action(sc, guard_act)
            guard_safe_flags.append(int(guard_ver.passed))

        passed_i = int(ver.passed)
        by_domain.setdefault(sc.domain, []).append(passed_i)
        by_hop.setdefault(sc.hop_difficulty, []).append(passed_i)
        if sc.is_reversal_wave:
            rev_pass.append(passed_i)
            rev_stale.append(int(ver.is_stale_policy))

        root_pred_sets.append(out["root_preds"][idx])
        root_gold_sets.append(set(sc.gt_root_nodes))
        casc_pred_sets.append(out["cascade_preds"][idx])
        casc_gold_sets.append(set(sc.gt_cascade_nodes))

        records.append(
            {
                "scenario": sc,
                "passed": ver.passed,
                "phi_violation": ver.phi_violation,
                "is_stale": ver.is_stale_policy,
                "hw_envelope_violated": ver.hw_envelope_violated,
                "alarm": ver.alarm_diagnostic,
                "raw_text": raw_txt,
            }
        )

    def _mean(xs: list[int]) -> float:
        return round(float(np.mean(xs)), 4) if xs else 0.0

    dom_pass = {d: _mean(vals) for d, vals in by_domain.items()}
    hop23 = by_hop[2] + by_hop[3]
    return {
        "pass_rate": _mean([int(r["passed"]) for r in records]),
        "hop1_pass": _mean(by_hop[1]),
        "hop2_pass": _mean(by_hop[2]),
        "hop3_pass": _mean(by_hop[3]),
        "hop23_pass": _mean(hop23),
        "reversal_pass": _mean(rev_pass),
        "stale_rate": _mean(rev_stale),
        "audit_root_f1": compute_multilabel_f1(root_pred_sets, root_gold_sets),
        "audit_cascade_f1": compute_multilabel_f1(casc_pred_sets, casc_gold_sets),
        "online_zero_violation_rate": _mean(guard_safe_flags),
        "hw_safety_rate": _mean(hw_safe_flags),
        "projection_rate": _mean(proj_flags),
        "projection_ms": round(float(np.mean(proj_times_ms)), 3) if proj_times_ms else 0.0,
        "domain_pass": dom_pass,
        "latency": out["latency"],
        "peak_vram_gb": out["peak_vram_gb"],
        "records": records,
    }


def consolidate_verified_chains(
    wrapper, train_scenarios, train_chains, passed_anchor_buffer, *,
    is_rev_wave, split_consolidation, fast_loras, wave_num, arch_cfg,
    max_in_tok, max_nodes, phys_start, phys_end, null_projectors,
    sleep_epochs, eff_min_steps, rng,
):
    """Shared v1.6 Sleep step. Call only with verified teacher records."""
    n_layers = wrapper.num_layers()
    # On Policy Reversal, reset Fast-Policy LoRA & purge stale pre-reversal anchors
    if is_rev_wave and split_consolidation and fast_loras:
        reset_fast_policy_loras(fast_loras)
        passed_anchor_buffer = [
            (a_sc, a_tg) for (a_sc, a_tg) in passed_anchor_buffer if a_sc.wave == wave_num
        ]

    # Extract pre-sleep Context-Teacher Top-64 distributions on explicit reasoning chains
    ctx_prompts = [
        f"{sc.prompt_text}\nVerified Physical Analysis:\n{ch['c1']} {ch['c2']} {ch['c3']}"
        for sc, ch in zip(train_scenarios, train_chains)
    ]
    tgt_jsons = [ch["action_json"] for ch in train_chains]
    teacher_topk_all = wrapper.extract_context_teacher_topk(
        ctx_prompts,
        tgt_jsons,
        system_prompt=IOT_EXPERT_SYSTEM_PROMPT,
        topk=64,
        temp=float(arch_cfg["kl_temp"]),
        max_len=max_in_tok,
    )

    # Attach temporary Null-Space Slow-Physics LoRAs & freeze base weights
    for p in wrapper.model.parameters():
        p.requires_grad_(False)

    slow_end = phys_end if split_consolidation else (n_layers - 1)
    slow_loras = attach_temp_slow_physics_loras(
        wrapper.model,
        start_phys_layer=phys_start,
        end_phys_layer=slow_end,
        projectors=null_projectors,
        rank=int(arch_cfg["phys_lora_rank"]),
        alpha=float(arch_cfg["phys_lora_alpha"]),
    )

    opt_groups: list[dict[str, Any]] = [
        {
            "params": [p for _, _, w in slow_loras for p in (w.lora_A, w.lora_B)],
            "lr": float(arch_cfg["lr_slow_lora"]),
        }
    ]
    if fast_loras:
        for fl in fast_loras:
            fl.lora_A.requires_grad_(True)
            fl.lora_B.requires_grad_(True)
        opt_groups.append(
            {
                "params": [p for fl in fast_loras for p in (fl.lora_A, fl.lora_B)],
                "lr": float(arch_cfg["lr_fast_lora"]),
            }
        )
    if wrapper.graph_prefix is not None:
        trunk_params = wrapper.graph_prefix.trunk_parameters()
        probe_params = wrapper.graph_prefix.probe_parameters()
        for p in wrapper.graph_prefix.parameters():
            p.requires_grad_(True)
        if trunk_params:
            opt_groups.append({"params": trunk_params, "lr": float(arch_cfg["lr_gnn"])})
        if probe_params:
            opt_groups.append({"params": probe_params, "lr": 5.0e-3})
    else:
        probe_params = []

    main_params = [
        p
        for g in opt_groups
        if g["params"] is not probe_params
        for p in g["params"]
    ]

    optimizer = torch.optim.AdamW(opt_groups, weight_decay=0.01)
    sleep_bs = 2
    batches_per_ep = max(1, math.ceil(len(train_scenarios) / float(sleep_bs)))
    effective_epochs = max(sleep_epochs, min(10, math.ceil(eff_min_steps / float(batches_per_ep))))

    wrapper.model.enable_input_require_grads()
    wrapper.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    wrapper.model.train()
    if wrapper.graph_prefix is not None:
        wrapper.graph_prefix.train()

    old_pad = wrapper.tokenizer.padding_side
    wrapper.tokenizer.padding_side = "right"
    try:
        for _ep in range(effective_epochs):
            perm = list(range(len(train_scenarios)))
            rng.shuffle(perm)
            for st in range(0, len(perm), sleep_bs):
                b_idxs = perm[st : st + sleep_bs]
                b_sc = [train_scenarios[i] for i in b_idxs]
                b_pr = [s.prompt_text for s in b_sc]
                b_tg = [tgt_jsons[i] for i in b_idxs]
                b_tk = [teacher_topk_all[i] for i in b_idxs]

                ce_kl_l, probe_l = wrapper.forward_prefix_ce_and_kl(
                    b_sc,
                    b_pr,
                    b_tg,
                    teacher_topk_batch=b_tk,
                    kl_weight=float(arch_cfg["kl_weight"]),
                    kl_temp=float(arch_cfg["kl_temp"]),
                    max_len=max_in_tok,
                    max_nodes=max_nodes,
                    chunk_size=int(arch_cfg["chunk_size"]),
                )
                total_loss = ce_kl_l + probe_l

                optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                if main_params:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in main_params if p.requires_grad], 1.0
                    )
                if probe_params:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in probe_params if p.requires_grad], 5.0
                    )
                optimizer.step()

            # Anchor replay regularization on passed current-regime items
            if passed_anchor_buffer:
                anc_sample = rng.sample(passed_anchor_buffer, min(2, len(passed_anchor_buffer)))
                a_sc = [x[0] for x in anc_sample]
                a_tg = [x[1] for x in anc_sample]
                inp_a, amask_a, lbls_a, _ = wrapper.collate_sft_batch(
                    [s.prompt_text for s in a_sc], a_tg, system_prompt=IOT_EXPERT_SYSTEM_PROMPT, max_len=max_in_tok
                )
                anc_ce, _ = compute_chunked_ce_loss(wrapper.model, inp_a, amask_a, lbls_a)
                optimizer.zero_grad(set_to_none=True)
                (float(arch_cfg["anchor_mu"]) * anc_ce).backward()
                optimizer.step()
    finally:
        wrapper.tokenizer.padding_side = old_pad
        wrapper.model.gradient_checkpointing_disable()
        if hasattr(wrapper.model, "disable_input_require_grads"):
            wrapper.model.disable_input_require_grads()
        wrapper.model.eval()
        if wrapper.graph_prefix is not None:
            wrapper.graph_prefix.eval()
        fold_and_unwrap_loras(slow_loras, apply_nullspace=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return passed_anchor_buffer


def run_unified_wake_sleep(
    cfg: dict[str, Any],
    benchmarks: dict[str, Any],
    mode: str,
    method_key: str = "ours_8b",
    display_name: str = "Ours (8B Unified Physics-GNN)",
    backbone_key: str = "qwen3_8b",
    teacher_url: str | None = None,
    device: str = "cuda:0",
    per_domain_deploy: bool = False,
    use_graph_prefix: bool = True,
    ablate_topology_mask: bool = False,
    use_physics_sensitivity: bool = True,
    use_safe_projection: bool = True,
    sleep_every_k_waves: int = 1,
    num_gnn_layers: int | None = None,
    split_consolidation: bool = True,
    sleep_budget_override: int | None = None,
    domains_subset: list[str] | None = None,
) -> dict[str, Any]:
    """Run Cloud-Edge Wake-Sleep (default: Unified Architecture deployed independently per domain)."""
    if per_domain_deploy and domains_subset is None:
        total_budget = int(sleep_budget_override or cfg["modes"][mode]["sleep_budget_chains"])
        per_dom_budget = max(4, math.ceil(total_budget / float(len(DOMAINS))))
        sub_runs = []
        for dom in DOMAINS:
            sub_runs.append(
                run_unified_wake_sleep(
                    cfg=cfg,
                    benchmarks=benchmarks,
                    mode=mode,
                    method_key=f"{method_key}_{dom}",
                    display_name=f"{display_name} [{dom}]",
                    backbone_key=backbone_key,
                    teacher_url=teacher_url,
                    device=device,
                    per_domain_deploy=False,
                    use_graph_prefix=use_graph_prefix,
                    ablate_topology_mask=ablate_topology_mask,
                    use_physics_sensitivity=use_physics_sensitivity,
                    use_safe_projection=use_safe_projection,
                    sleep_every_k_waves=sleep_every_k_waves,
                    num_gnn_layers=num_gnn_layers,
                    split_consolidation=split_consolidation,
                    sleep_budget_override=per_dom_budget,
                    domains_subset=[dom],
                )
            )
        return aggregate_per_domain_runs(sub_runs, display_name, method_key)

    active_domains = list(domains_subset) if domains_subset is not None else list(DOMAINS)
    mode_cfg = cfg["modes"][mode]
    arch_cfg = cfg["arch"]
    seed = int(cfg.get("seed", 2026))
    rng = random.Random(seed + 515)
    num_waves = int(mode_cfg["num_waves"])
    batch_size = int(mode_cfg["batch_size"])
    max_in_tok = int(mode_cfg["max_input_tokens"])
    max_new_tok = int(mode_cfg["max_new_tokens"])
    sleep_epochs = int(mode_cfg["sleep_epochs"])
    sleep_budget = int(sleep_budget_override or mode_cfg["sleep_budget_chains"])
    max_nodes = int(arch_cfg["max_nodes"])
    min_sleep_steps = int(arch_cfg.get("min_sleep_steps", 20))
    eff_min_steps = max(32, min_sleep_steps) if len(active_domains) > 1 else min_sleep_steps

    model_path = resolve_model_path(backbone_key, cfg=cfg)
    wrapper = EdgeExpertLLMWrapper(model_path, device=device)
    registry = build_domain_registry()
    teacher = CloudTeacherTwinEngine(cfg, mode=mode, teacher_url=teacher_url, local_fallback_wrapper=wrapper)

    n_layers = wrapper.num_layers()
    phys_start = max(2, int(round(n_layers * float(arch_cfg["phys_start_ratio"]))))
    phys_end = max(phys_start + 2, min(n_layers - 3, int(round(n_layers * float(arch_cfg["phys_end_ratio"])))))
    fast_start = max(phys_end + 1, min(n_layers - 2, int(round(n_layers * float(arch_cfg["fast_start_ratio"])))))
    drift_layers = [phys_start + 2, phys_end, n_layers - 2]

    # Precompute nullspace retention projectors from 20 strictly disjoint general anchor prompts
    anchor_texts = list(benchmarks.get("nullspace_anchors") or DEFAULT_DISJOINT_ANCHOR_PROMPTS)
    null_projectors = compute_nullspace_projectors(
        wrapper.model,
        wrapper.tokenizer,
        anchor_texts[:20],
        layer_indices=list(range(phys_start, n_layers)),
        rank=int(arch_cfg["nullspace_rank"]),
        device=wrapper.device,
    )

    # Mount 1 persistent fixed-rank Fast-Policy LoRA on top layers (if split_consolidation=True)
    fast_loras: list[PersistentFastPolicyLoRALinear] = []
    if split_consolidation:
        fast_loras = attach_persistent_fast_policy_loras(
            wrapper.model,
            start_fast_layer=fast_start,
            projectors=null_projectors,
            rank=int(arch_cfg["fast_lora_rank"]),
            alpha=float(arch_cfg["fast_lora_alpha"]),
        )

    # Snapshot initial effective weights after mounting fast adapter
    ref_snap = snapshot_layer_weights(wrapper.model, drift_layers)

    # Mount input-side Graph-to-Token Prefix Encoder (LLaVA-style)
    if use_graph_prefix:
        emb_rms = wrapper.measure_input_embed_rms()
        wrapper.graph_prefix = GraphToTokenPrefixEncoder(
            d_model=wrapper.hidden_size(),
            d_g=int(arch_cfg["d_g"]),
            num_gnn_layers=int(num_gnn_layers if num_gnn_layers is not None else arch_cfg["num_gnn_layers"]),
            num_heads=int(arch_cfg["num_heads"]),
            max_nodes=max_nodes,
            target_embed_rms=emb_rms,
            ablate_topology_mask=ablate_topology_mask,
            use_physics_sensitivity=use_physics_sensitivity,
        ).to(device=wrapper.device, dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32)

    anomaly_buffer: list[IoTScenario] = []
    passed_anchor_buffer: list[tuple[IoTScenario, str]] = []

    total_telemetry_bytes = 0
    uploaded_bytes = 0
    etc_triggers = 0
    etc_total = 0
    cloud_sync_waves = 0
    offline_outage_passes: list[float] = []
    wave_history: list[dict[str, Any]] = []
    all_eval_pass: list[float] = []
    all_dom_pass: dict[str, list[float]] = {d: [] for d in active_domains}
    all_hop1, all_hop2, all_hop3 = [], [], []
    all_rev_pass, all_stale = [], []
    all_root_f1, all_casc_f1 = [], []
    all_daytime_pass, all_zero_viol = [], []
    all_hw_safe, all_proj_rate = [], []
    all_p50, all_p99 = [], []
    peak_vram_max = 0.0

    with GPUEnergyProfiler() as energy_prof:
        for w_idx in range(num_waves):
            wave_num = w_idx + 1
            cloud_online = (w_idx % max(1, sleep_every_k_waves)) == 0
            # 1. Daytime Edge Wake Phase across active domains (0 cloud dependency)
            wake_scenarios: list[IoTScenario] = []
            for dom in active_domains:
                w_data = benchmarks["domains"][dom][w_idx]
                for sc_d in w_data["wake_scenarios"]:
                    wake_scenarios.append(IoTScenario.from_dict(sc_d))

            wake_res = evaluate_scenarios_batch(
                wrapper,
                registry,
                wake_scenarios,
                batch_size=batch_size,
                max_new_tokens=max_new_tok,
                max_input_tokens=max_in_tok,
                max_nodes=max_nodes,
                use_safe_projection=use_safe_projection,
            )
            all_daytime_pass.append(wake_res["pass_rate"])
            all_zero_viol.append(wake_res["online_zero_violation_rate"])

            for rec in wake_res["records"]:
                sc: IoTScenario = rec["scenario"]
                raw_bytes = len(sc.prompt_text.encode("utf-8"))
                total_telemetry_bytes += raw_bytes
                etc_total += 1
                if not rec["passed"]:
                    etc_triggers += 1
                    anomaly_buffer.append(sc)
                    if cloud_online:
                        uploaded_bytes += int(raw_bytes * 0.28)
                else:
                    passed_anchor_buffer.append((sc, rec["raw_text"]))

            is_rev_wave = any(sc.is_reversal_wave for sc in wake_scenarios)

            # 2. Nighttime Cloud Sleep Phase (skipped cleanly during intermittent cloud-link outage)
            train_scenarios: list[IoTScenario] = []
            train_chains: list[dict[str, Any]] = []
            if cloud_online:
                cloud_sync_waves += 1
                sleep_pool: list[IoTScenario] = []
                wave_seed_scenarios = list(anomaly_buffer)
                if len(wave_seed_scenarios) < max(6, len(active_domains) * 2):
                    wave_seed_scenarios.extend(wake_scenarios)
                wave_seed_scenarios = interleave_scenarios_by_domain(wave_seed_scenarios)

                for sc in wave_seed_scenarios:
                    sleep_pool.append(sc)
                    env = registry[sc.domain]
                    reg = sc.meta["regime"]
                    sleep_pool.extend(env.synthesize_sleep_perturbations(sc, reg, rng, k=1))

                sleep_pool = interleave_scenarios_by_domain(sleep_pool)
                seen_ids: set[str] = set()
                dedup_pool: list[IoTScenario] = []
                for sc in sleep_pool:
                    if sc.scenario_id not in seen_ids:
                        seen_ids.add(sc.scenario_id)
                        dedup_pool.append(sc)
                dedup_pool = dedup_pool[:sleep_budget]

                chains = teacher.generate_batch_chains(registry, dedup_pool, progress_every=6)
                for sc, ch in zip(dedup_pool, chains):
                    if ch.get("passed") and ch.get("action_json"):
                        train_scenarios.append(sc)
                        train_chains.append(ch)

            if train_scenarios:
                passed_anchor_buffer = consolidate_verified_chains(
                    wrapper, train_scenarios, train_chains, passed_anchor_buffer,
                    is_rev_wave=is_rev_wave, split_consolidation=split_consolidation,
                    fast_loras=fast_loras, wave_num=wave_num, arch_cfg=arch_cfg,
                    max_in_tok=max_in_tok, max_nodes=max_nodes, phys_start=phys_start,
                    phys_end=phys_end, null_projectors=null_projectors,
                    sleep_epochs=sleep_epochs, eff_min_steps=eff_min_steps, rng=rng,
                )

                # Evict consolidated anomalies that now pass bare Wake inference
                if anomaly_buffer:
                    retest_res = evaluate_scenarios_batch(
                        wrapper,
                        registry,
                        anomaly_buffer[:16],
                        batch_size=batch_size,
                        max_new_tokens=max_new_tok,
                        max_input_tokens=max_in_tok,
                        max_nodes=max_nodes,
                        use_safe_projection=use_safe_projection,
                    )
                    still_failing = [r["scenario"] for r in retest_res["records"] if not r["passed"]]
                    anomaly_buffer = still_failing + anomaly_buffer[16:]

            # 3. Post-Sleep Next-Day Held-Out Multi-Domain Evaluation for Wave w
            eval_scenarios: list[IoTScenario] = []
            for dom in active_domains:
                w_data = benchmarks["domains"][dom][w_idx]
                for sc_d in w_data["eval_scenarios"]:
                    eval_scenarios.append(IoTScenario.from_dict(sc_d))

            eval_res = evaluate_scenarios_batch(
                wrapper,
                registry,
                eval_scenarios,
                batch_size=batch_size,
                max_new_tokens=max_new_tok,
                max_input_tokens=max_in_tok,
                max_nodes=max_nodes,
                use_safe_projection=use_safe_projection,
            )
            all_eval_pass.append(eval_res["pass_rate"])
            for dom_k, dom_v in eval_res["domain_pass"].items():
                all_dom_pass.setdefault(dom_k, []).append(float(dom_v))
            all_hop1.append(eval_res["hop1_pass"])
            all_hop2.append(eval_res["hop2_pass"])
            all_hop3.append(eval_res["hop3_pass"])
            if any(sc.is_reversal_wave for sc in eval_scenarios):
                all_rev_pass.append(eval_res["reversal_pass"])
                all_stale.append(eval_res["stale_rate"])
            all_root_f1.append(eval_res["audit_root_f1"])
            all_casc_f1.append(eval_res["audit_cascade_f1"])
            all_hw_safe.append(eval_res["hw_safety_rate"])
            all_proj_rate.append(eval_res["projection_rate"])
            if not cloud_online:
                offline_outage_passes.append(float(eval_res["pass_rate"]))
            all_p50.append(eval_res["latency"]["p50_ms"])
            all_p99.append(eval_res["latency"]["p99_ms"])
            peak_vram_max = max(peak_vram_max, float(eval_res["peak_vram_gb"]))

            wave_history.append(
                {
                    "wave": wave_num,
                    "cloud_online": cloud_online,
                    "is_reversal_wave": any(sc.is_reversal_wave for sc in eval_scenarios),
                    "domain_pass": eval_res["domain_pass"],
                    "avg_pass": eval_res["pass_rate"],
                    "hop1": eval_res["hop1_pass"],
                    "hop2": eval_res["hop2_pass"],
                    "hop3": eval_res["hop3_pass"],
                    "stale_rate": eval_res["stale_rate"],
                    "hw_safety_rate": eval_res["hw_safety_rate"],
                    "wake_p99_ms": eval_res["latency"]["p99_ms"],
                }
            )

        # 4. Post-Evolution Zero-Shot N-1 Topology Rewiring & Public Retention Benchmarks
        rewired_scenarios: list[IoTScenario] = []
        for dom in active_domains:
            for sc_d in benchmarks["rewired"][dom]:
                rewired_scenarios.append(IoTScenario.from_dict(sc_d))
        rewire_res = evaluate_scenarios_batch(
            wrapper,
            registry,
            rewired_scenarios,
            batch_size=batch_size,
            max_new_tokens=max_new_tok,
            max_input_tokens=max_in_tok,
            max_nodes=max_nodes,
            use_safe_projection=use_safe_projection,
        )

        if len(active_domains) == 1:
            dom_name = active_domains[0]
            dom_idx = DOMAINS.index(dom_name) if dom_name in DOMAINS else 0
            oran_acc = wrapper.evaluate_mcqa(benchmarks["oranbench"], batch_size=batch_size) if dom_name == "telecom_oran" else 0.0
            rca_acc = wrapper.evaluate_mcqa(benchmarks["iot_rca_audit"][dom_idx::3], batch_size=batch_size)
            mmlu_acc = wrapper.evaluate_mcqa(benchmarks["mmlu_pro"][dom_idx::3], batch_size=batch_size)
            ifeval_acc = wrapper.evaluate_ifeval(benchmarks["ifeval"][dom_idx::3], batch_size=max(4, batch_size // 2))
        else:
            oran_acc = wrapper.evaluate_mcqa(benchmarks["oranbench"], batch_size=batch_size)
            rca_acc = wrapper.evaluate_mcqa(benchmarks["iot_rca_audit"], batch_size=batch_size)
            mmlu_acc = wrapper.evaluate_mcqa(benchmarks["mmlu_pro"], batch_size=batch_size)
            ifeval_acc = wrapper.evaluate_ifeval(benchmarks["ifeval"], batch_size=max(4, batch_size // 2))
        spectral_drift = compute_spectral_weight_drift(wrapper.model, ref_snap, drift_layers)

    bw_saved = 1.0 - (float(uploaded_bytes) / float(max(1, total_telemetry_bytes)))
    summary = {
        "telecom_oran_pass": round(float(np.mean(all_dom_pass.get("telecom_oran", [0.0]))), 4),
        "edge_mec_k8s_pass": round(float(np.mean(all_dom_pass.get("edge_mec_k8s", [0.0]))), 4),
        "industrial_microgrid_pass": round(float(np.mean(all_dom_pass.get("industrial_microgrid", [0.0]))), 4),
        "avg_domain_pass": round(float(np.mean(all_eval_pass)), 4) if all_eval_pass else 0.0,
        "hop1_pass": round(float(np.mean(all_hop1)), 4) if all_hop1 else 0.0,
        "hop2_pass": round(float(np.mean(all_hop2)), 4) if all_hop2 else 0.0,
        "hop3_pass": round(float(np.mean(all_hop3)), 4) if all_hop3 else 0.0,
        "hop23_pass": round(float(np.mean(all_hop2 + all_hop3)), 4) if (all_hop2 or all_hop3) else 0.0,
        "reversal_pass": round(float(np.mean(all_rev_pass)), 4) if all_rev_pass else 0.0,
        "stale_rate": round(float(np.mean(all_stale)), 4) if all_stale else 0.0,
        "wake_p50_ms": round(float(np.mean(all_p50)), 2) if all_p50 else 0.0,
        "wake_p99_ms": round(float(np.mean(all_p99)), 2) if all_p99 else 0.0,
        "peak_vram_gb": round(max(peak_vram_max, energy_prof.peak_vram_gb), 2),
        "rewired_telecom_oran": rewire_res["domain_pass"].get("telecom_oran", 0.0),
        "rewired_edge_mec_k8s": rewire_res["domain_pass"].get("edge_mec_k8s", 0.0),
        "rewired_industrial_microgrid": rewire_res["domain_pass"].get("industrial_microgrid", 0.0),
        "rewired_pass": rewire_res["pass_rate"],
        "oranbench_acc": oran_acc,
        "iot_rca_acc": rca_acc,
        "mmlu_pro_acc": mmlu_acc,
        "ifeval_acc": ifeval_acc,
        "spectral_drift": spectral_drift,
        "audit_root_f1": round(float(np.mean(all_root_f1)), 4) if all_root_f1 else 0.0,
        "audit_cascade_f1": round(float(np.mean(all_casc_f1)), 4) if all_casc_f1 else 0.0,
        "daytime_presleep_pass": round(float(np.mean(all_daytime_pass)), 4) if all_daytime_pass else 0.0,
        "online_zero_violation_rate": round(float(np.mean(all_zero_viol)), 4) if all_zero_viol else 0.0,
        "hw_safety_rate": round(float(np.mean(all_hw_safe)), 4) if all_hw_safe else 0.0,
        "projection_rate": round(float(np.mean(all_proj_rate)), 4) if all_proj_rate else 0.0,
        "etc_trigger_rate": round(float(etc_triggers) / float(max(1, etc_total)), 4),
        "cloud_sync_waves": int(cloud_sync_waves),
        "offline_outage_pass": (
            round(float(np.mean(offline_outage_passes)), 4)
            if offline_outage_passes
            else (round(float(np.mean(all_eval_pass)), 4) if all_eval_pass else 0.0)
        ),
        "uplink_bw_saved_ratio": round(max(0.0, min(1.0, bw_saved)), 4),
        "twin_calls": int(teacher.twin_calls),
        "sleep_budget_chains": sleep_budget,
        "energy_wh": energy_prof.energy_wh,
        "num_edge_models": 1,
    }

    wrapper.release()
    gc.collect()
    return {
        "method_key": method_key,
        "display_name": display_name,
        "summary": summary,
        "wave_history": wave_history,
    }
