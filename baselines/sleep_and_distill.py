"""Baselines Group 3: Google Sleep, Coconut Latent CoT, Cloud-31B Action-Only, and Cloud-31B Explicit CoT."""

from __future__ import annotations

import gc
import json
import math
import random
from typing import Any

import torch
import torch.nn.functional as F

from baselines.common_eval import (
    BaselineMetricsAccumulator,
    build_local_daytime_repair_pairs,
    collect_rewired_scenarios,
    collect_wave_scenarios,
    run_final_public_and_rewire_eval,
    sft_step_on_pairs,
)
from common.env_resolver import resolve_model_path, strip_thinking
from common.metrics_tracker import (
    GPUEnergyProfiler,
    LatencyTracker,
    aggregate_per_domain_runs,
    snapshot_layer_weights,
)
from core.cloud_teacher_rollout import CloudTeacherTwinEngine, interleave_scenarios_by_domain
from core.model_wrapper import EdgeExpertLLMWrapper, compute_chunked_ce_loss, forward_last_hidden
from core.nullspace_consolidator import (
    attach_temp_nullspace_loras,
    compute_nullspace_projectors,
    fold_and_unwrap_loras,
)
from core.sleep_trainer import DOMAINS, evaluate_scenarios_batch
from iot_domains.base import IOT_EXPERT_SYSTEM_PROMPT, IoTScenario, extract_json_action
from iot_domains.benchmark_loader import DEFAULT_DISJOINT_ANCHOR_PROMPTS, build_domain_registry


def _run_coconut_wake_eval(
    wrapper: EdgeExpertLLMWrapper,
    registry: dict[str, Any],
    scenarios: list[IoTScenario],
    latent_steps: int = 3,
    batch_size: int = 8,
    max_in_tok: int = 1792,
    max_new_tok: int = 192,
) -> dict[str, Any]:
    """Coconut autoregressive continuous latent thought rollout before JSON decoding."""
    import numpy as np
    import time

    wrapper.model.eval()
    old_pad = wrapper.tokenizer.padding_side
    wrapper.tokenizer.padding_side = "left"
    tracker = LatencyTracker()
    texts: list[str] = []
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    emb_layer = wrapper.model.get_input_embeddings()
    chats = [wrapper.build_chat_text(sc.prompt_text, system_prompt=IOT_EXPERT_SYSTEM_PROMPT) for sc in scenarios]
    try:
        with torch.inference_mode():
            for st in range(0, len(chats), batch_size):
                chunk = chats[st : st + batch_size]
                enc = wrapper.tokenizer(
                    chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_in_tok
                ).to(wrapper.device)
                cur_embeds = emb_layer(enc["input_ids"])
                cur_mask = enc["attention_mask"]

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                # Autoregressive continuous latent steps (no topology mask, no hop supervision)
                for _ in range(latent_steps):
                    h_last, _ = forward_last_hidden(wrapper.model, enc["input_ids"], cur_mask) if cur_embeds is None else (
                        wrapper.model.model(inputs_embeds=cur_embeds, attention_mask=cur_mask, use_cache=False).last_hidden_state,
                        None,
                    )
                    next_emb = h_last[:, -1:, :].to(dtype=cur_embeds.dtype)
                    cur_embeds = torch.cat([cur_embeds, next_emb], dim=1)
                    cur_mask = torch.cat(
                        [cur_mask, torch.ones((cur_mask.shape[0], 1), device=cur_mask.device, dtype=cur_mask.dtype)],
                        dim=1,
                    )
                gen = wrapper.model.generate(
                    inputs_embeds=cur_embeds,
                    attention_mask=cur_mask,
                    max_new_tokens=max_new_tok,
                    do_sample=False,
                    pad_token_id=wrapper.tokenizer.pad_token_id,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                ms = ((time.perf_counter() - t0) * 1000.0) / max(len(chunk), 1)
                for _ in chunk:
                    tracker.add(ms)

                for row_i in range(gen.shape[0]):
                    dec = wrapper.tokenizer.decode(gen[row_i], skip_special_tokens=True)
                    texts.append(strip_thinking(dec))
    finally:
        wrapper.tokenizer.padding_side = old_pad

    peak_vram = round(float(torch.cuda.max_memory_allocated()) / (1024**3), 2) if torch.cuda.is_available() else 0.0
    by_dom: dict[str, list[int]] = {}
    by_hop: dict[int, list[int]] = {1: [], 2: [], 3: []}
    rev_p, rev_s, z_viol = [], [], []
    for sc, txt in zip(scenarios, texts):
        ver = registry[sc.domain].verify_action(sc, extract_json_action(txt))
        p_i = int(ver.passed)
        by_dom.setdefault(sc.domain, []).append(p_i)
        by_hop.setdefault(sc.hop_difficulty, []).append(p_i)
        if sc.is_reversal_wave:
            rev_p.append(p_i)
            rev_s.append(int(ver.is_stale_policy))
        z_viol.append(p_i)

    def _m(xs: list[int]) -> float:
        return round(float(np.mean(xs)), 4) if xs else 0.0

    return {
        "pass_rate": _m(z_viol),
        "hop1_pass": _m(by_hop[1]),
        "hop2_pass": _m(by_hop[2]),
        "hop3_pass": _m(by_hop[3]),
        "hop23_pass": _m(by_hop[2] + by_hop[3]),
        "reversal_pass": _m(rev_p),
        "stale_rate": _m(rev_s),
        "online_zero_violation_rate": _m(z_viol),
        "domain_pass": {d: _m(v) for d, v in by_dom.items()},
        "latency": tracker.summary(),
        "peak_vram_gb": peak_vram,
    }


def run_sleep_or_distill_baseline(
    cfg: dict[str, Any],
    benchmarks: dict[str, Any],
    mode: str,
    method_key: str,
    display_name: str,
    teacher_url: str | None = None,
    device: str = "cuda:0",
    per_domain_deploy: bool = False,
    domains_subset: list[str] | None = None,
    sleep_budget_override: int | None = None,
) -> dict[str, Any]:
    if per_domain_deploy and domains_subset is None:
        total_budget = int(sleep_budget_override or cfg["modes"][mode]["sleep_budget_chains"])
        per_dom_budget = max(4, math.ceil(total_budget / float(len(DOMAINS))))
        sub_runs = [
            run_sleep_or_distill_baseline(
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
    base_method = method_key
    for dom in DOMAINS:
        if base_method.endswith(f"_{dom}"):
            base_method = base_method[: -len(f"_{dom}")]
            break

    mode_cfg = cfg["modes"][mode]
    llcb_cfg = cfg["arch"]
    seed = int(cfg.get("seed", 2026))
    rng = random.Random(seed + 1313)
    num_waves = int(mode_cfg["num_waves"])
    batch_size = int(mode_cfg["batch_size"])
    max_in_tok = int(mode_cfg["max_input_tokens"])
    max_new_tok = 384 if base_method == "cloud31b_explicit_cot" else int(mode_cfg["max_new_tokens"])
    sleep_epochs = int(mode_cfg["sleep_epochs"])
    sleep_budget = int(sleep_budget_override or mode_cfg["sleep_budget_chains"])

    model_path = resolve_model_path("qwen3_8b", cfg=cfg)
    wrapper = EdgeExpertLLMWrapper(model_path, device=device)
    registry = build_domain_registry()

    n_layers = wrapper.num_layers()
    mid_idx = max(4, min(n_layers - 4, int(round(n_layers * float(llcb_cfg["phys_end_ratio"])))))
    start_l = max(2, int(round(n_layers * 0.40)))
    drift_layers = [mid_idx - 2, mid_idx, n_layers - 2]
    ref_snap = snapshot_layer_weights(wrapper.model, drift_layers)

    use_31b_teacher = base_method in ("cloud31b_action_distill", "cloud31b_explicit_cot")
    teacher = CloudTeacherTwinEngine(cfg, mode=mode, teacher_url=teacher_url, local_fallback_wrapper=wrapper) if use_31b_teacher else None

    null_projs: dict[tuple[int, str], torch.Tensor] = {}
    if use_31b_teacher:
        anchor_texts = list(benchmarks.get("nullspace_anchors") or DEFAULT_DISJOINT_ANCHOR_PROMPTS)[:20]
        null_projs = compute_nullspace_projectors(
            wrapper.model, wrapper.tokenizer, anchor_texts, list(range(start_l, n_layers)), rank=96, device=wrapper.device
        )

    acc = BaselineMetricsAccumulator(method_key, display_name, sleep_budget_chains=sleep_budget if use_31b_teacher else 0)
    replay_pairs: list[tuple[IoTScenario, str]] = []

    with GPUEnergyProfiler() as energy_prof:
        for w_idx in range(num_waves):
            wave_num = w_idx + 1
            wake_sc = collect_wave_scenarios(benchmarks, w_idx, "wake_scenarios", domains=active_domains)
            acc.record_wake_traffic(wake_sc, upload_fraction=0.35 if use_31b_teacher else 0.0)

            # Build Sleep training pairs according to paradigm
            train_pairs: list[tuple[IoTScenario, str]] = []
            if base_method == "google_sleep":
                # Stage 1: Self-generated context-teacher answers (no verifier!)
                ctx_prompts = [
                    f"Operational Regime Update:\n{registry[sc.domain].get_regime_notice(sc.meta['regime'])}\n\n{sc.prompt_text}"
                    for sc in wake_sc
                ]
                self_preds = wrapper.generate_texts_batched(
                    ctx_prompts, system_prompt=IOT_EXPERT_SYSTEM_PROMPT, batch_size=min(8, len(ctx_prompts)), max_new_tokens=192
                )
                for sc, pred in zip(wake_sc, self_preds):
                    act = extract_json_action(pred)
                    if act:
                        train_pairs.append((sc, json.dumps(act, separators=(",", ":"), ensure_ascii=False)))
                if not train_pairs:
                    train_pairs = build_local_daytime_repair_pairs(registry, wake_sc)

            elif base_method == "coconut_latent":
                train_pairs = build_local_daytime_repair_pairs(registry, wake_sc)

            else:
                # Cloud-31B + Twin verified chains (Round-Robin across active domains; no Graph Prefix / no KL)
                assert teacher is not None
                dream_pool: list[IoTScenario] = []
                for sc in wake_sc:
                    dream_pool.append(sc)
                    dream_pool.extend(registry[sc.domain].synthesize_sleep_perturbations(sc, sc.meta["regime"], rng, k=1))
                dream_pool = interleave_scenarios_by_domain(dream_pool)
                sub_pool = dream_pool[:sleep_budget]
                chains = teacher.generate_batch_chains(registry, sub_pool, progress_every=6)
                for sc, ch in zip(sub_pool, chains):
                    if ch.get("passed") and ch.get("action_json"):
                        if base_method == "cloud31b_explicit_cot":
                            full_cot = (
                                f"<c1_root>{ch['c1']}</c1_root>\n"
                                f"<c2_cascade>{ch['c2']}</c2_cascade>\n"
                                f"<c3_margin>{ch['c3']}</c3_margin>\n"
                                f"<action>{ch['action_json']}</action>"
                            )
                            train_pairs.append((sc, full_cot))
                        else:
                            train_pairs.append((sc, ch["action_json"]))

            if train_pairs:
                for p in wrapper.model.parameters():
                    p.requires_grad_(False)
                attached = attach_temp_nullspace_loras(
                    wrapper.model,
                    start_layer=start_l,
                    mid_layer_idx=mid_idx,
                    projectors=null_projs,
                    rank=16,
                    alpha=32.0,
                    split_consolidation=use_31b_teacher,
                )
                opt = torch.optim.AdamW([p for _, _, w in attached for p in (w.lora_A, w.lora_B)], lr=2.0e-4)
                mix = list(train_pairs) + (rng.sample(replay_pairs, min(4, len(replay_pairs))) if replay_pairs else [])
                sft_step_on_pairs(wrapper, mix, opt, rng, epochs=sleep_epochs, batch_size=2, max_len=max_in_tok)

                # Google Sleep Stage 2: RL Dreaming scored by context-teacher likelihood (no verifier)
                if base_method == "google_sleep":
                    dream_sc = wake_sc[: min(4, len(wake_sc))]
                    cands = wrapper.generate_texts_batched(
                        [s.prompt_text for s in dream_sc], system_prompt=IOT_EXPERT_SYSTEM_PROMPT,
                        batch_size=4, max_new_tokens=160, do_sample=True, temperature=0.8,
                    )
                    rl_pairs = [(s, json.dumps(extract_json_action(c))) for s, c in zip(dream_sc, cands) if extract_json_action(c)]
                    if rl_pairs:
                        sft_step_on_pairs(wrapper, rl_pairs, opt, rng, epochs=1, batch_size=4, max_len=max_in_tok)

                fold_and_unwrap_loras(attached, apply_nullspace=use_31b_teacher)
                replay_pairs.extend(train_pairs[:6])
                replay_pairs = replay_pairs[-48:]

            # Post-Sleep held-out evaluation for Wave w
            eval_sc = collect_wave_scenarios(benchmarks, w_idx, "eval_scenarios", domains=active_domains)
            if base_method == "coconut_latent":
                eval_res = _run_coconut_wake_eval(
                    wrapper, registry, eval_sc, latent_steps=3,
                    batch_size=max(4, batch_size // 2), max_in_tok=max_in_tok, max_new_tok=max_new_tok,
                )
            else:
                eval_res = evaluate_scenarios_batch(
                    wrapper,
                    registry,
                    eval_sc,
                    batch_size=batch_size,
                    max_new_tokens=max_new_tok,
                    max_input_tokens=max_in_tok,
                    stop_on_json=(base_method != "cloud31b_explicit_cot"),
                )
            acc.record_wave_eval(wave_num, eval_sc, eval_res)

        if base_method == "coconut_latent":
            rw_sc = collect_rewired_scenarios(benchmarks, domains=active_domains)
            rewire_res = _run_coconut_wake_eval(
                wrapper, registry, rw_sc, latent_steps=3,
                batch_size=max(4, batch_size // 2), max_in_tok=max_in_tok, max_new_tok=max_new_tok,
            )
            bs = batch_size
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
            from common.metrics_tracker import compute_spectral_weight_drift

            drift = compute_spectral_weight_drift(wrapper.model, ref_snap, drift_layers)
        else:
            mode_cfg_eval = dict(mode_cfg)
            mode_cfg_eval["max_new_tokens"] = max_new_tok
            rewire_res, oran_acc, rca_acc, mmlu_acc, ifeval_acc, drift = run_final_public_and_rewire_eval(
                wrapper,
                registry,
                benchmarks,
                mode_cfg_eval,
                ref_snap,
                drift_layers,
                domains=active_domains,
                stop_on_json=(base_method != "cloud31b_explicit_cot"),
            )

    wrapper.release()
    gc.collect()
    return acc.finalize(
        rewire_res, oran_acc, rca_acc, mmlu_acc, ifeval_acc, drift, energy_prof,
        twin_calls=int(teacher.twin_calls) if teacher is not None else 0,
    )
