"""The full A method list and associated runners."""
from __future__ import annotations

from typing import Any, Callable

FULL_METHODS = [
    "ours_8b",
    "ours_4b",
    "local_rule_guardrail",
    "pure_gnn_policy",
    "cloud31b_direct",
    "cloud31b_action_distill",
    "cloud31b_explicit_cot",
    "google_sleep",
    "continual_olora",
    "alphaedit",
    "naive_sft",
    "hybrid_rag",
    "frozen_base",
    "frozen_4b",
    "ab_per_domain_specialists",
    "ab_static_adjacency",
    "ab_no_graph_prefix",
    "ab_1hop_gnn",
    "ab_no_topo_mask",
    "ab_no_fast_policy_split",
    "ab_no_safe_projection",
    "budget_5min",
    "budget_15min",
    "budget_30min",
    "outage_2w",
    "outage_4w",
]


def build_method_specs() -> dict[str, tuple[str, Callable[..., dict[str, Any]]]]:
    # Defer the model stack so that --plan also works in a CPU-only environment.
    from baselines.classical_and_gnn import (
        run_cloud31b_direct,
        run_local_rule_guardrail,
        run_pure_gnn_policy,
    )
    from baselines.continual_peft_and_edit import run_peft_or_edit_baseline
    from baselines.sleep_and_distill import run_sleep_or_distill_baseline
    from baselines.static_and_rag import run_static_or_rag_baseline
    from core.sleep_trainer import run_unified_wake_sleep

    return {
        "ours_8b": (
            "Ours (8B Unified Physics-GNN)",
            lambda cfg, bm, mode, teacher_url, dev: run_unified_wake_sleep(
                cfg, bm, mode, method_key="ours_8b", display_name="Ours (8B Unified Physics-GNN)",
                backbone_key="qwen3_8b", teacher_url=teacher_url, device=dev,
            ),
        ),
        "ours_4b": (
            "Ours (4B Unified Edge Gateway)",
            lambda cfg, bm, mode, teacher_url, dev: run_unified_wake_sleep(
                cfg, bm, mode, method_key="ours_4b", display_name="Ours (4B Unified Edge Gateway)",
                backbone_key="qwen3_4b", teacher_url=teacher_url, device=dev,
            ),
        ),
        "local_rule_guardrail": (
            "Local Rule Guardrail",
            lambda cfg, bm, mode, _tu, _dev: run_local_rule_guardrail(
                cfg, bm, mode, method_key="local_rule_guardrail", display_name="Local Rule Guardrail",
            ),
        ),
        "pure_gnn_policy": (
            "Pure-GNN Numerical Policy",
            lambda cfg, bm, mode, teacher_url, dev: run_pure_gnn_policy(
                cfg, bm, mode, method_key="pure_gnn_policy", display_name="Pure-GNN Numerical Policy",
                teacher_url=teacher_url, device=dev,
            ),
        ),
        "cloud31b_direct": (
            "Cloud-31B Direct (Sync WAN)",
            lambda cfg, bm, mode, teacher_url, dev: run_cloud31b_direct(
                cfg, bm, mode, method_key="cloud31b_direct", display_name="Cloud-31B Direct (Sync WAN)",
                teacher_url=teacher_url, device=dev,
            ),
        ),
        "cloud31b_action_distill": (
            "Cloud-31B Action-Only Distill",
            lambda cfg, bm, mode, teacher_url, dev: run_sleep_or_distill_baseline(
                cfg, bm, mode, "cloud31b_action_distill", "Cloud-31B Action-Only Distill",
                teacher_url=teacher_url, device=dev,
            ),
        ),
        "cloud31b_explicit_cot": (
            "Cloud-31B Explicit CoT",
            lambda cfg, bm, mode, teacher_url, dev: run_sleep_or_distill_baseline(
                cfg, bm, mode, "cloud31b_explicit_cot", "Cloud-31B Explicit CoT",
                teacher_url=teacher_url, device=dev,
            ),
        ),
        "google_sleep": (
            "Google Sleep (Self-Gen)",
            lambda cfg, bm, mode, teacher_url, dev: run_sleep_or_distill_baseline(
                cfg, bm, mode, "google_sleep", "Google Sleep (Self-Gen)", teacher_url=teacher_url, device=dev,
            ),
        ),
        "coconut_latent": (
            "Coconut (Latent CoT)",
            lambda cfg, bm, mode, teacher_url, dev: run_sleep_or_distill_baseline(
                cfg, bm, mode, "coconut_latent", "Coconut (Latent CoT)", teacher_url=teacher_url, device=dev,
            ),
        ),
        "continual_olora": (
            "Continual O-LoRA",
            lambda cfg, bm, mode, _tu, dev: run_peft_or_edit_baseline(
                cfg, bm, mode, "continual_olora", "Continual O-LoRA", device=dev,
            ),
        ),
        "sd_lora": (
            "SD-LoRA (ICLR'25)",
            lambda cfg, bm, mode, _tu, dev: run_peft_or_edit_baseline(
                cfg, bm, mode, "sd_lora", "SD-LoRA (ICLR'25)", device=dev,
            ),
        ),
        "alphaedit": (
            "AlphaEdit (ICLR'25)",
            lambda cfg, bm, mode, _tu, dev: run_peft_or_edit_baseline(
                cfg, bm, mode, "alphaedit", "AlphaEdit (ICLR'25)", device=dev,
            ),
        ),
        "ewc_replay": (
            "EWC + Replay",
            lambda cfg, bm, mode, _tu, dev: run_peft_or_edit_baseline(
                cfg, bm, mode, "ewc_replay", "EWC + Replay", device=dev,
            ),
        ),
        "naive_sft": (
            "Naive Continual SFT",
            lambda cfg, bm, mode, _tu, dev: run_peft_or_edit_baseline(
                cfg, bm, mode, "naive_sft", "Naive Continual SFT", device=dev,
            ),
        ),
        "hipporag2": (
            "HippoRAG 2 (PPR)",
            lambda cfg, bm, mode, _tu, dev: run_static_or_rag_baseline(
                cfg, bm, mode, "hipporag2", "HippoRAG 2 (PPR)", device=dev,
            ),
        ),
        "hybrid_rag": (
            "Hybrid-RAG (ORANSight)",
            lambda cfg, bm, mode, _tu, dev: run_static_or_rag_baseline(
                cfg, bm, mode, "hybrid_rag", "Hybrid-RAG (ORANSight)", device=dev,
            ),
        ),
        "frozen_base": (
            "Frozen Qwen3-8B",
            lambda cfg, bm, mode, _tu, dev: run_static_or_rag_baseline(
                cfg, bm, mode, "frozen_base", "Frozen Qwen3-8B", backbone_key="qwen3_8b", device=dev,
            ),
        ),
        "frozen_4b": (
            "Frozen Qwen3-4B",
            lambda cfg, bm, mode, _tu, dev: run_static_or_rag_baseline(
                cfg, bm, mode, "frozen_4b", "Frozen Qwen3-4B", backbone_key="qwen3_4b", device=dev,
            ),
        ),
        # Ablation & Sleep Window Budget variants
        "ab_per_domain_specialists": (
            "3 Separate Specialists (Per-Dom)",
            lambda cfg, bm, mode, teacher_url, dev: run_unified_wake_sleep(
                cfg, bm, mode, method_key="ab_per_domain_specialists", display_name="3 Separate Specialists (Per-Dom)",
                teacher_url=teacher_url, device=dev, per_domain_deploy=True,
            ),
        ),
        "ab_no_graph_prefix": (
            "Ours w/o Graph Prefix",
            lambda cfg, bm, mode, teacher_url, dev: run_unified_wake_sleep(
                cfg, bm, mode, method_key="ab_no_graph_prefix", display_name="Ours w/o Graph Prefix",
                teacher_url=teacher_url, device=dev, use_graph_prefix=False,
            ),
        ),
        "ab_1hop_gnn": (
            "Ours (1-Hop GNN Prefix)",
            lambda cfg, bm, mode, teacher_url, dev: run_unified_wake_sleep(
                cfg, bm, mode, method_key="ab_1hop_gnn", display_name="Ours (1-Hop GNN Prefix)",
                teacher_url=teacher_url, device=dev, num_gnn_layers=1,
            ),
        ),
        "ab_no_topo_mask": (
            "Ours w/o Topo Mask",
            lambda cfg, bm, mode, teacher_url, dev: run_unified_wake_sleep(
                cfg, bm, mode, method_key="ab_no_topo_mask", display_name="Ours w/o Topo Mask",
                teacher_url=teacher_url, device=dev, ablate_topology_mask=True,
            ),
        ),
        "ab_no_fast_policy_split": (
            "Ours w/o Fast-Policy Split",
            lambda cfg, bm, mode, teacher_url, dev: run_unified_wake_sleep(
                cfg, bm, mode, method_key="ab_no_fast_policy_split", display_name="Ours w/o Fast-Policy Split",
                teacher_url=teacher_url, device=dev, split_consolidation=False,
            ),
        ),
        "ab_static_adjacency": (
            "Ours w/ Static Adjacency",
            lambda cfg, bm, mode, teacher_url, dev: run_unified_wake_sleep(
                cfg, bm, mode, method_key="ab_static_adjacency", display_name="Ours w/ Static Adjacency",
                teacher_url=teacher_url, device=dev, use_physics_sensitivity=False,
            ),
        ),
        "ab_no_safe_projection": (
            "Ours w/o Safe Envelope Proj",
            lambda cfg, bm, mode, teacher_url, dev: run_unified_wake_sleep(
                cfg, bm, mode, method_key="ab_no_safe_projection", display_name="Ours w/o Safe Envelope Proj",
                teacher_url=teacher_url, device=dev, use_safe_projection=False,
            ),
        ),
        "outage_2w": (
            "Outage 50% (Sleep Every 2w)",
            lambda cfg, bm, mode, teacher_url, dev: run_unified_wake_sleep(
                cfg, bm, mode, method_key="outage_2w", display_name="Outage 50% (Sleep Every 2w)",
                teacher_url=teacher_url, device=dev, sleep_every_k_waves=2,
            ),
        ),
        "outage_4w": (
            "Outage 75% (Sleep Every 4w)",
            lambda cfg, bm, mode, teacher_url, dev: run_unified_wake_sleep(
                cfg, bm, mode, method_key="outage_4w", display_name="Outage 75% (Sleep Every 4w)",
                teacher_url=teacher_url, device=dev, sleep_every_k_waves=4,
            ),
        ),
        "budget_5min": (
            "Sleep Window 5m (12 chains)",
            lambda cfg, bm, mode, teacher_url, dev: run_unified_wake_sleep(
                cfg, bm, mode, method_key="budget_5min", display_name="Sleep Window 5m (12 chains)",
                teacher_url=teacher_url, device=dev, sleep_budget_override=12,
            ),
        ),
        "budget_15min": (
            "Sleep Window 15m (24 chains)",
            lambda cfg, bm, mode, teacher_url, dev: run_unified_wake_sleep(
                cfg, bm, mode, method_key="budget_15min", display_name="Sleep Window 15m (24 chains)",
                teacher_url=teacher_url, device=dev, sleep_budget_override=24,
            ),
        ),
        "budget_30min": (
            "Sleep Window 30m (36 chains)",
            lambda cfg, bm, mode, teacher_url, dev: run_unified_wake_sleep(
                cfg, bm, mode, method_key="budget_30min", display_name="Sleep Window 30m (36 chains)",
                teacher_url=teacher_url, device=dev, sleep_budget_override=36,
            ),
        ),
    }
