"""Physics-vs-Policy Split Null-Space LoRA Consolidator & Hop-3 Latent Unbinding."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


TARGET_PROJ_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj")


def get_decoder_layers(model: Any) -> list[nn.Module]:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        inner = model.base_model.model
        if hasattr(inner, "model") and hasattr(inner.model, "layers"):
            return list(inner.model.layers)
    raise AttributeError("Cannot locate decoder layers on causal LM.")


def _find_parent_and_linear(layer: nn.Module, proj_name: str) -> tuple[nn.Module, str, nn.Module] | None:
    for parent_attr in ("self_attn", "mlp"):
        parent = getattr(layer, parent_attr, None)
        if parent is not None and hasattr(parent, proj_name):
            mod = getattr(parent, proj_name)
            return parent, proj_name, mod
    return None


@torch.no_grad()
def compute_nullspace_projectors(
    model: Any,
    tokenizer: Any,
    anchor_texts: list[str],
    layer_indices: list[int],
    rank: int = 96,
    device: str = "cuda:0",
) -> dict[tuple[int, str], torch.Tensor]:
    """Compute top-k retention subspace U_0 per (layer, proj_group) on GPU using Gram eigh."""
    if not anchor_texts:
        return {}
    layers = get_decoder_layers(model)
    # Group projections sharing exact input activations:
    # 'attn_in' -> q/k/v/up_proj, 'o_in' -> o_proj, 'down_in' -> down_proj
    grams: dict[tuple[int, str], torch.Tensor] = {}
    handles: list[Any] = []

    def _make_hook(l_idx: int, grp: str):
        def _hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            if not inputs:
                return
            x = inputs[0].detach()
            if x.dim() == 3:
                x = x.reshape(-1, x.shape[-1])
            # Subsample tokens to bound compute
            if x.shape[0] > 256:
                step = max(1, x.shape[0] // 256)
                x = x[::step]
            xf = x.float()
            g = torch.matmul(xf.T, xf)
            key = (l_idx, grp)
            if key not in grams:
                grams[key] = g
            else:
                grams[key].add_(g)
        return _hook

    for idx in layer_indices:
        if not (0 <= idx < len(layers)):
            continue
        blk = layers[idx]
        if hasattr(blk, "self_attn"):
            if hasattr(blk.self_attn, "q_proj"):
                handles.append(blk.self_attn.q_proj.register_forward_pre_hook(_make_hook(idx, "attn_in")))
            if hasattr(blk.self_attn, "o_proj"):
                handles.append(blk.self_attn.o_proj.register_forward_pre_hook(_make_hook(idx, "o_in")))
        if hasattr(blk, "mlp") and hasattr(blk.mlp, "down_proj"):
            handles.append(blk.mlp.down_proj.register_forward_pre_hook(_make_hook(idx, "down_in")))

    was_training = model.training
    model.eval()
    try:
        for start in range(0, len(anchor_texts), 8):
            chunk = anchor_texts[start : start + 8]
            enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            model(**enc, use_cache=False)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    projectors: dict[tuple[int, str], torch.Tensor] = {}
    for (l_idx, grp), g_mat in grams.items():
        eigvals, eigvecs = torch.linalg.eigh(g_mat)
        k = min(rank, eigvecs.shape[1])
        u0 = eigvecs[:, -k:].contiguous()  # [in_f, k]
        # Map group keys to individual projection names
        if grp == "attn_in":
            for pname in ("q_proj", "k_proj", "v_proj", "up_proj"):
                projectors[(l_idx, pname)] = u0
        elif grp == "o_in":
            projectors[(l_idx, "o_proj")] = u0
        elif grp == "down_in":
            projectors[(l_idx, "down_proj")] = u0
    return projectors


class NullSpaceTempLoRALinear(nn.Module):
    """Temporary Sleep LoRA adapter that folds null-space projected deltas cleanly into base weights."""

    def __init__(
        self,
        base_linear: nn.Linear,
        u_core: torch.Tensor | None,
        role: str = "slow_physics",
        rank: int = 16,
        alpha: float = 32.0,
    ) -> None:
        super().__init__()
        self.base_linear = base_linear
        self.base_linear.weight.requires_grad_(False)
        if self.base_linear.bias is not None:
            self.base_linear.bias.requires_grad_(False)

        in_f = base_linear.in_features
        out_f = base_linear.out_features
        dev = base_linear.weight.device
        dt = base_linear.weight.dtype

        if u_core is not None and u_core.numel() > 0 and u_core.shape[0] == in_f:
            self.register_buffer("u_core", u_core.to(device=dev, dtype=dt))
        else:
            self.register_buffer("u_core", torch.empty((in_f, 0), device=dev, dtype=dt))

        self.role = role
        self.scale = float(alpha) / float(max(1, rank))
        self.lora_A = nn.Parameter(torch.empty((rank, in_f), device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros((out_f, rank), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_linear(x)
        x_proj = x.to(device=self.lora_A.device, dtype=self.lora_A.dtype)
        if self.u_core.shape[1] > 0:
            u = self.u_core.to(device=x_proj.device, dtype=x_proj.dtype)
            x_proj = x_proj - torch.matmul(torch.matmul(x_proj, u), u.T)
        lora_out = torch.matmul(torch.matmul(x_proj, self.lora_A.T), self.lora_B.T) * self.scale
        return out + lora_out.to(dtype=out.dtype, device=out.device)

    @torch.no_grad()
    def compute_projected_delta(self, apply_nullspace: bool = True) -> torch.Tensor:
        delta = torch.matmul(self.lora_B.float(), self.lora_A.float()) * self.scale
        if apply_nullspace and self.u_core.shape[1] > 0:
            u = self.u_core.float()
            delta = delta - torch.matmul(torch.matmul(delta, u), u.T)
        return delta.to(device=self.base_linear.weight.device, dtype=self.base_linear.weight.dtype)


class PersistentFastPolicyLoRALinear(nn.Module):
    """Fixed-rank persistent top-layer LoRA for fast operational policy adaptation (never merged into W_0)."""

    def __init__(
        self,
        base_linear: nn.Linear,
        u_core: torch.Tensor | None = None,
        rank: int = 8,
        alpha: float = 16.0,
    ) -> None:
        super().__init__()
        self.base_linear = base_linear
        self.base_linear.weight.requires_grad_(False)
        if self.base_linear.bias is not None:
            self.base_linear.bias.requires_grad_(False)

        in_f = base_linear.in_features
        out_f = base_linear.out_features
        dev = base_linear.weight.device
        dt = base_linear.weight.dtype

        if u_core is not None and u_core.numel() > 0 and u_core.shape[0] == in_f:
            self.register_buffer("u_core", u_core.to(device=dev, dtype=dt))
        else:
            self.register_buffer("u_core", torch.empty((in_f, 0), device=dev, dtype=dt))

        self.rank = rank
        self.scale = float(alpha) / float(max(1, rank))
        self.lora_A = nn.Parameter(torch.empty((rank, in_f), device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros((out_f, rank), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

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
    def reset_fast_policy(self) -> None:
        """Instantaneously wipe stale regime habits on Policy Reversal without touching W_0."""
        nn.init.kaiming_uniform_(self.lora_A.data, a=math.sqrt(5))
        self.lora_B.data.zero_()

    @torch.no_grad()
    def effective_weight(self) -> torch.Tensor:
        delta = torch.matmul(self.lora_B.float(), self.lora_A.float()) * self.scale
        if self.u_core.shape[1] > 0:
            u = self.u_core.float()
            delta = delta - torch.matmul(torch.matmul(delta, u), u.T)
        return self.base_linear.weight.detach().float() + delta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_linear(x)
        x_proj = x.to(device=self.lora_A.device, dtype=self.lora_A.dtype)
        if self.u_core.shape[1] > 0:
            u = self.u_core.to(device=x_proj.device, dtype=x_proj.dtype)
            x_proj = x_proj - torch.matmul(torch.matmul(x_proj, u), u.T)
        lora_out = torch.matmul(torch.matmul(x_proj, self.lora_A.T), self.lora_B.T) * self.scale
        return out + lora_out.to(dtype=out.dtype, device=out.device)


def attach_persistent_fast_policy_loras(
    model: Any,
    start_fast_layer: int,
    projectors: dict[tuple[int, str], torch.Tensor],
    rank: int = 8,
    alpha: float = 16.0,
) -> list[PersistentFastPolicyLoRALinear]:
    """Mount 1 fixed-rank PersistentFastPolicyLoRALinear set on top layers[start_fast_layer..L-1]."""
    layers = get_decoder_layers(model)
    fast_list: list[PersistentFastPolicyLoRALinear] = []
    for idx in range(max(0, start_fast_layer), len(layers)):
        blk = layers[idx]
        for pname in TARGET_PROJ_NAMES:
            found = _find_parent_and_linear(blk, pname)
            if found is None:
                continue
            parent, attr, mod = found
            if isinstance(mod, (NullSpaceTempLoRALinear, PersistentFastPolicyLoRALinear)):
                mod = mod.base_linear
            fast_mod = PersistentFastPolicyLoRALinear(
                mod, u_core=projectors.get((idx, pname)), rank=rank, alpha=alpha
            )
            setattr(parent, attr, fast_mod)
            fast_list.append(fast_mod)
    return fast_list


@torch.no_grad()
def reset_fast_policy_loras(fast_loras: list[PersistentFastPolicyLoRALinear]) -> None:
    for mod in fast_loras:
        mod.reset_fast_policy()


def attach_temp_slow_physics_loras(
    model: Any,
    start_phys_layer: int,
    end_phys_layer: int,
    projectors: dict[tuple[int, str], torch.Tensor],
    rank: int = 16,
    alpha: float = 32.0,
) -> list[tuple[nn.Module, str, NullSpaceTempLoRALinear]]:
    """Wrap slow-physics layers[start_phys_layer..end_phys_layer] with temporary Sleep LoRAs."""
    layers = get_decoder_layers(model)
    attached: list[tuple[nn.Module, str, NullSpaceTempLoRALinear]] = []
    hi = min(len(layers) - 1, end_phys_layer)
    for idx in range(max(0, start_phys_layer), hi + 1):
        blk = layers[idx]
        for pname in TARGET_PROJ_NAMES:
            found = _find_parent_and_linear(blk, pname)
            if found is None:
                continue
            parent, attr, mod = found
            if isinstance(mod, PersistentFastPolicyLoRALinear):
                # Never overwrite a persistent fast policy adapter
                continue
            if isinstance(mod, NullSpaceTempLoRALinear):
                mod = mod.base_linear
            wrapper = NullSpaceTempLoRALinear(
                mod, u_core=projectors.get((idx, pname)), role="slow_physics", rank=rank, alpha=alpha
            )
            setattr(parent, attr, wrapper)
            attached.append((parent, attr, wrapper))
    return attached


def attach_temp_nullspace_loras(
    model: Any,
    start_layer: int,
    mid_layer_idx: int,
    projectors: dict[tuple[int, str], torch.Tensor],
    rank: int = 16,
    alpha: float = 32.0,
    split_consolidation: bool = True,
) -> list[tuple[nn.Module, str, NullSpaceTempLoRALinear]]:
    """Legacy wrapper delegating to attach_temp_slow_physics_loras across layers[start_layer..end]."""
    layers = get_decoder_layers(model)
    proj_map = projectors if split_consolidation else {}
    return attach_temp_slow_physics_loras(
        model,
        start_phys_layer=start_layer,
        end_phys_layer=len(layers) - 1,
        projectors=proj_map,
        rank=rank,
        alpha=alpha,
    )


@torch.no_grad()
def fold_and_unwrap_loras(
    attached: list[tuple[nn.Module, str, NullSpaceTempLoRALinear]],
    apply_nullspace: bool = True,
) -> None:
    """Fold slow-physics deltas directly into native base weights and restore plain nn.Linear."""
    for parent, attr, wrapper in attached:
        delta = wrapper.compute_projected_delta(apply_nullspace=apply_nullspace)
        wrapper.base_linear.weight.data.add_(delta)
        setattr(parent, attr, wrapper.base_linear)
