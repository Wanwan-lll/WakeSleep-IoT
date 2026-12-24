"""Baselines Group 2: Naive SFT, EWC+Replay, Continual O-LoRA, SD-LoRA (ICLR'25), and AlphaEdit."""

from __future__ import annotations

import gc
import math
import random
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines.common_eval import (
    BaselineMetricsAccumulator,
    build_local_daytime_repair_pairs,
    collect_wave_scenarios,
    run_final_public_and_rewire_eval,
    sft_step_on_pairs,
)
from common.env_resolver import resolve_model_path
from common.metrics_tracker import GPUEnergyProfiler, aggregate_per_domain_runs, snapshot_layer_weights
from core.model_wrapper import EdgeExpertLLMWrapper, compute_chunked_ce_loss
from core.nullspace_consolidator import (
    TARGET_PROJ_NAMES,
    _find_parent_and_linear,
    compute_nullspace_projectors,
    get_decoder_layers,
)
from core.sleep_trainer import DOMAINS, evaluate_scenarios_batch
from iot_domains.base import IOT_EXPERT_SYSTEM_PROMPT, IoTScenario
from iot_domains.benchmark_loader import DEFAULT_DISJOINT_ANCHOR_PROMPTS, build_domain_registry


class StackedContinualLoRALinear(nn.Module):
    """Multi-branch continual LoRA (O-LoRA / SD-LoRA) accumulating frozen branches at Wake."""

    def __init__(self, base_linear: nn.Linear, mode: str = "olora", rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base_linear = base_linear
        self.base_linear.weight.requires_grad_(False)
        if self.base_linear.bias is not None:
            self.base_linear.bias.requires_grad_(False)
        self.mode = mode
        self.rank = rank
        self.scale = float(alpha) / float(max(1, rank))
        self.frozen_A: list[torch.Tensor] = []
        self.frozen_B: list[torch.Tensor] = []
        self.frozen_mag: list[torch.Tensor] = []

        in_f, out_f = base_linear.in_features, base_linear.out_features
        dev, dt = base_linear.weight.device, base_linear.weight.dtype
        self.cur_A = nn.Parameter(torch.empty((rank, in_f), device=dev, dtype=dt))
        self.cur_B = nn.Parameter(torch.zeros((out_f, rank), device=dev, dtype=dt))
        self.cur_mag = nn.Parameter(torch.ones((1,), device=dev, dtype=dt)) if mode == "sd_lora" else None
        nn.init.kaiming_uniform_(self.cur_A, a=math.sqrt(5))

    @property
    def weight(self) -> torch.Tensor:
        return self.base_linear.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base_linear.bias

    @property
    def in_features(self) -> int:
        return self.base_linear.in_features

    @property
    def out_features(self) -> int:
        return self.base_linear.out_features

    @torch.no_grad()
    def effective_weight(self) -> torch.Tensor:
        eff = self.base_linear.weight.detach().float().clone()
        for idx, (fa, fb) in enumerate(zip(self.frozen_A, self.frozen_B)):
            delta = torch.matmul(fb.detach().float(), fa.detach().float()) * self.scale
            if self.mode == "sd_lora" and idx < len(self.frozen_mag):
                norm_d = torch.norm(fb.float()) * torch.norm(fa.float()) + 1e-6
                delta = delta * (self.frozen_mag[idx].detach().float() / norm_d)
            eff = eff + delta.to(device=eff.device)
        cur_delta = torch.matmul(self.cur_B.detach().float(), self.cur_A.detach().float()) * self.scale
        if self.cur_mag is not None:
            cur_norm = torch.norm(self.cur_B.float()) * torch.norm(self.cur_A.float()) + 1e-6
            cur_delta = cur_delta * (self.cur_mag.detach().float() / cur_norm)
        return (eff + cur_delta.to(device=eff.device)).to(dtype=self.base_linear.weight.dtype)

    def freeze_and_spawn_next(self) -> None:
        self.frozen_A.append(self.cur_A.detach().clone())
        self.frozen_B.append(self.cur_B.detach().clone())
        if self.cur_mag is not None:
            self.frozen_mag.append(self.cur_mag.detach().clone())
        nn.init.kaiming_uniform_(self.cur_A.data, a=math.sqrt(5))
        self.cur_B.data.zero_()
        if self.cur_mag is not None:
            self.cur_mag.data.fill_(1.0)

    def ortho_penalty(self) -> torch.Tensor:
        if not self.frozen_A:
            return self.cur_A.sum() * 0.0
        pen = self.cur_A.new_zeros((), dtype=torch.float32)
        a_cur = self.cur_A.float()
        for a_prev in self.frozen_A:
            prod = torch.matmul(a_cur, a_prev.float().T)
            pen = pen + torch.sum(prod * prod)
        return pen

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_linear(x)
        # Execute every accumulated branch sequentially (captures real O-LoRA Wake latency growth)
        for idx, (fa, fb) in enumerate(zip(self.frozen_A, self.frozen_B)):
            delta = torch.matmul(torch.matmul(x, fa.T), fb.T) * self.scale
            if self.mode == "sd_lora" and idx < len(self.frozen_mag):
                norm_d = torch.norm(fb.float()) * torch.norm(fa.float()) + 1e-6
                delta = delta * (self.frozen_mag[idx].to(dtype=delta.dtype) / norm_d.to(dtype=delta.dtype))
            out = out + delta.to(dtype=out.dtype)

        cur_delta = torch.matmul(torch.matmul(x, self.cur_A.T), self.cur_B.T) * self.scale
        if self.cur_mag is not None:
            cur_norm = torch.norm(self.cur_B.float()) * torch.norm(self.cur_A.float()) + 1e-6
            cur_delta = cur_delta * (self.cur_mag.to(dtype=cur_delta.dtype) / cur_norm.to(dtype=cur_delta.dtype))
        return out + cur_delta.to(dtype=out.dtype)


def run_peft_or_edit_baseline(
    cfg: dict[str, Any],
    benchmarks: dict[str, Any],
    mode: str,
    method_key: str,
    display_name: str,
    device: str = "cuda:0",
    per_domain_deploy: bool = False,
    domains_subset: list[str] | None = None,
) -> dict[str, Any]:
    if per_domain_deploy and domains_subset is None:
        sub_runs = [
            run_peft_or_edit_baseline(
                cfg=cfg,
                benchmarks=benchmarks,
                mode=mode,
                method_key=f"{method_key}_{dom}",
                display_name=f"{display_name} [{dom}]",
                device=device,
                per_domain_deploy=False,
                domains_subset=[dom],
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
    seed = int(cfg.get("seed", 2026))
    rng = random.Random(seed + 909)
    num_waves = int(mode_cfg["num_waves"])
    batch_size = int(mode_cfg["batch_size"])
    max_in_tok = int(mode_cfg["max_input_tokens"])
    max_new_tok = int(mode_cfg["max_new_tokens"])
    sleep_epochs = int(mode_cfg["sleep_epochs"])

    model_path = resolve_model_path("qwen3_8b", cfg=cfg)
    wrapper = EdgeExpertLLMWrapper(model_path, device=device)
    registry = build_domain_registry()

    n_layers = wrapper.num_layers()
    mid_idx = max(4, min(n_layers - 4, int(round(n_layers * 0.67))))
    start_l = max(2, int(round(n_layers * 0.45)))
    drift_layers = [mid_idx - 2, mid_idx, n_layers - 2]
    ref_snap = snapshot_layer_weights(wrapper.model, drift_layers)
    layers = get_decoder_layers(wrapper.model)

    stacked_mods: list[StackedContinualLoRALinear] = []
    null_projs: dict[tuple[int, str], torch.Tensor] = {}
    ewc_anchor: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    replay_pool: list[tuple[IoTScenario, str]] = []

    if base_method in ("continual_olora", "sd_lora"):
        lora_mode = "olora" if base_method == "continual_olora" else "sd_lora"
        for p in wrapper.model.parameters():
            p.requires_grad_(False)
        for li in range(start_l, n_layers):
            blk = layers[li]
            for pname in TARGET_PROJ_NAMES:
                found = _find_parent_and_linear(blk, pname)
                if found is None:
                    continue
                parent, attr, mod = found
                smod = StackedContinualLoRALinear(mod, mode=lora_mode, rank=8, alpha=16.0)
                setattr(parent, attr, smod)
                stacked_mods.append(smod)
    elif base_method == "alphaedit":
        anchor_texts = list(benchmarks.get("nullspace_anchors") or DEFAULT_DISJOINT_ANCHOR_PROMPTS)[:16]
        edit_layers = list(range(max(0, mid_idx - 4), min(n_layers, mid_idx + 4)))
        null_projs = compute_nullspace_projectors(
            wrapper.model, wrapper.tokenizer, anchor_texts, edit_layers, rank=96, device=wrapper.device
        )

    acc = BaselineMetricsAccumulator(method_key, display_name)

    with GPUEnergyProfiler() as energy_prof:
        for w_idx in range(num_waves):
            wave_num = w_idx + 1
            wake_sc = collect_wave_scenarios(benchmarks, w_idx, "wake_scenarios", domains=active_domains)
            acc.record_wake_traffic(wake_sc, upload_fraction=0.35)

            # Daytime local repair pairs (single-node conservative guardrail; no 31B multi-hop twin)
            train_pairs = build_local_daytime_repair_pairs(registry, wake_sc)

            if base_method in ("continual_olora", "sd_lora"):
                params = [
                    p
                    for m in stacked_mods
                    for p in ([m.cur_A, m.cur_B] + ([m.cur_mag] if m.cur_mag is not None else []))
                ]
                for p in params:
                    p.requires_grad_(True)
                opt = torch.optim.AdamW(params, lr=2.0e-4)

                def _ortho() -> torch.Tensor:
                    w = 0.45 if base_method == "continual_olora" else 0.15
                    return w * sum((m.ortho_penalty() for m in stacked_mods), torch.tensor(0.0, device=wrapper.device))

                sft_step_on_pairs(wrapper, train_pairs, opt, rng, epochs=sleep_epochs, batch_size=2, max_len=max_in_tok, extra_loss_fn=_ortho)
                for m in stacked_mods:
                    m.freeze_and_spawn_next()

            elif base_method == "alphaedit":
                for p in wrapper.model.parameters():
                    p.requires_grad_(False)
                edit_params: list[tuple[int, nn.Parameter]] = []
                for li in range(max(0, mid_idx - 4), min(n_layers, mid_idx + 4)):
                    dp = getattr(getattr(layers[li], "mlp", None), "down_proj", None)
                    if dp is not None:
                        dp.weight.requires_grad_(True)
                        edit_params.append((li, dp.weight))
                opt = torch.optim.AdamW([p for _, p in edit_params], lr=3.5e-5, weight_decay=0.0)
                edit_epochs = max(2, sleep_epochs // 2)
                old_pad = wrapper.tokenizer.padding_side
                wrapper.tokenizer.padding_side = "right"
                wrapper.model.enable_input_require_grads()
                wrapper.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                wrapper.model.train()
                try:
                    for _ep in range(edit_epochs):
                        idxs = list(range(len(train_pairs)))
                        rng.shuffle(idxs)
                        for st in range(0, len(idxs), 2):
                            b = [train_pairs[i] for i in idxs[st : st + 2]]
                            inp, amask, lbls, _ = wrapper.collate_sft_batch(
                                [s.prompt_text for s, _ in b],
                                [t for _, t in b],
                                system_prompt=IOT_EXPERT_SYSTEM_PROMPT,
                                max_len=max_in_tok,
                            )
                            loss, _ = compute_chunked_ce_loss(wrapper.model, inp, amask, lbls)
                            opt.zero_grad(set_to_none=True)
                            loss.backward()
                            # Project gradient into general retention nullspace
                            with torch.no_grad():
                                for li, param in edit_params:
                                    u0 = null_projs.get((li, "down_proj"))
                                    if u0 is not None and param.grad is not None:
                                        g = param.grad.float()
                                        u = u0.float()
                                        param.grad.copy_((g - torch.matmul(torch.matmul(g, u), u.T)).to(dtype=param.grad.dtype))
                            torch.nn.utils.clip_grad_norm_([p for _, p in edit_params], 1.0)
                            opt.step()
                finally:
                    wrapper.model.gradient_checkpointing_disable()
                    wrapper.model.eval()
                    wrapper.tokenizer.padding_side = old_pad

            else:  # naive_sft or ewc_replay
                for p in wrapper.model.parameters():
                    p.requires_grad_(False)
                tunable: list[tuple[str, nn.Parameter]] = []
                for li in range(start_l, n_layers):
                    blk = layers[li]
                    for attr, par in (
                        (f"l{li}.o_proj", getattr(getattr(blk, "self_attn", None), "o_proj", None)),
                        (f"l{li}.down_proj", getattr(getattr(blk, "mlp", None), "down_proj", None)),
                    ):
                        if par is not None:
                            par.weight.requires_grad_(True)
                            tunable.append((attr, par.weight))

                opt = torch.optim.AdamW([p for _, p in tunable], lr=3.5e-5)
                mix_pairs = list(train_pairs)
                def _ewc_loss() -> torch.Tensor:
                    if base_method != "ewc_replay" or not ewc_anchor:
                        return torch.tensor(0.0, device=wrapper.device)
                    reg_l = torch.tensor(0.0, device=wrapper.device)
                    for nm, par in tunable:
                        if nm in ewc_anchor:
                            w_old, f_diag = ewc_anchor[nm]
                            diff = par.float() - w_old.to(device=par.device)
                            reg_l = reg_l + 0.08 * torch.sum(f_diag.to(device=par.device) * diff * diff)
                    return reg_l

                if base_method == "ewc_replay" and replay_pool:
                    mix_pairs.extend(rng.sample(replay_pool, min(len(replay_pool), len(train_pairs))))

                sft_step_on_pairs(wrapper, mix_pairs, opt, rng, epochs=sleep_epochs, batch_size=2, max_len=max_in_tok, extra_loss_fn=_ewc_loss)
                if base_method == "ewc_replay":
                    replay_pool.extend(train_pairs)
                    replay_pool = replay_pool[-64:]
                    for nm, par in tunable:
                        g_sq = (par.grad.detach().float() ** 2).mean() if par.grad is not None else torch.tensor(1e-3)
                        f_val = torch.clamp(g_sq, min=1e-4, max=1.0).cpu()
                        ewc_anchor[nm] = (par.detach().float().cpu().clone(), f_val)

            # Post-adaptation held-out evaluation for Wave w
            eval_sc = collect_wave_scenarios(benchmarks, w_idx, "eval_scenarios", domains=active_domains)
            eval_res = evaluate_scenarios_batch(
                wrapper,
                registry,
                eval_sc,
                batch_size=batch_size,
                max_new_tokens=max_new_tok,
                max_input_tokens=max_in_tok,
            )
            acc.record_wave_eval(wave_num, eval_sc, eval_res)

        rewire_res, oran_acc, rca_acc, mmlu_acc, ifeval_acc, drift = run_final_public_and_rewire_eval(
            wrapper, registry, benchmarks, mode_cfg, ref_snap, drift_layers, domains=active_domains
        )

    wrapper.release()
    gc.collect()
    return acc.finalize(rewire_res, oran_acc, rca_acc, mmlu_acc, ifeval_acc, drift, energy_prof)
