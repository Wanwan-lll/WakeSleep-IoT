"""Unified Coupled Cyber-Physical Graph abstraction across multi-domain IoT subsystems."""

from __future__ import annotations

import math
import random
import re
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any


def safe_int(val: Any, default: int) -> int:
    if isinstance(val, bool) or val is None:
        return default
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(round(val)) if math.isfinite(val) else default
    if isinstance(val, str):
        m = re.search(r"-?\d+", val)
        return int(m.group(0)) if m else default
    if isinstance(val, dict):
        for k in ("node_id", "cell_id", "service_id", "bus_id", "id", "value"):
            if k in val:
                return safe_int(val[k], default)
    if isinstance(val, (list, tuple)) and val:
        return safe_int(val[0], default)
    return default


def safe_float(val: Any, default: float) -> float:
    if isinstance(val, bool) or val is None:
        return default
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else default
    if isinstance(val, str):
        m = re.search(r"-?\d+(?:\.\d+)?", val)
        return float(m.group(0)) if m else default
    if isinstance(val, dict) and "value" in val:
        return safe_float(val["value"], default)
    if isinstance(val, (list, tuple)) and val:
        return safe_float(val[0], default)
    return default


def iter_neighbor_adjustments(nbr_adj: Any, max_nodes: int = 12) -> list[tuple[int, dict[str, Any]]]:
    """Normalize neighbor_adjustments whether emitted as dict {'3': {...}} or list [{'id': 3, ...}]."""
    out: list[tuple[int, dict[str, Any]]] = []
    if isinstance(nbr_adj, dict):
        for k, v in nbr_adj.items():
            nid = safe_int(k, -1)
            if 0 <= nid < max_nodes and isinstance(v, dict):
                out.append((nid, v))
    elif isinstance(nbr_adj, list):
        for v in nbr_adj:
            if not isinstance(v, dict):
                continue
            nid = -1
            for k in ("node_id", "cell_id", "service_id", "bus_id", "id"):
                if k in v:
                    nid = safe_int(v[k], -1)
                    break
            if 0 <= nid < max_nodes:
                out.append((nid, v))
    return out


@dataclass
class IoTScenario:
    scenario_id: str
    domain: str
    wave: int
    hop_difficulty: int
    is_reversal_wave: bool
    regime_id: str
    regime_desc: str
    num_nodes: int
    adjacency: list[list[float]]
    node_states: list[dict[str, Any]]
    prompt_text: str
    gt_root_nodes: list[int]
    gt_cascade_nodes: list[int]
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "IoTScenario":
        return cls(**data)


@dataclass
class VerificationResult:
    passed: bool
    phi_violation: float
    alarm_diagnostic: str
    is_stale_policy: bool = False
    violated_nodes: list[int] = field(default_factory=list)
    node_deltas: dict[int, float] = field(default_factory=dict)
    hw_envelope_violated: bool = False


def build_structured_iot_prompt(
    domain_title: str,
    wave: int,
    regime_id: str,
    regime_summary: str,
    node_lines: list[str],
    adjacency: list[list[float]],
    schema_hint: str,
    extra_context: str = "",
) -> str:
    """Format multi-node telemetry with explicit [REGIME] and [NODE_i] span delimiters."""
    edge_parts: list[str] = []
    n = len(adjacency)
    for i in range(n):
        nbrs = [
            f"{j}:{adjacency[i][j]:.2f}"
            for j in range(n)
            if i != j and adjacency[i][j] > 1e-4
        ]
        if nbrs:
            edge_parts.append(f"N{i}->[{','.join(nbrs)}]")
    topo_line = " | ".join(edge_parts)

    blocks = [
        f"Domain: {domain_title} | Wave: {wave}",
        f"[REGIME] id={regime_id} | {regime_summary} [/REGIME]",
    ]
    if extra_context.strip():
        blocks.append(f"Operational Context:\n{extra_context.strip()}")
    blocks.append(f"Coupling Topology Edges (weight in (0,1]):\n{topo_line}")
    blocks.append("Node Telemetry States:\n" + "\n".join(node_lines))
    blocks.append(f"Required Output JSON Schema:\n{schema_hint}")
    return "\n\n".join(blocks)


class BaseIoTDomainEnv(ABC):
    """Abstract coupled cyber-physical IoT simulator (black-box forward verification only)."""

    domain_name: str = ""
    num_nodes: int = 8

    def __init__(
        self,
        mask_text_hop_roles: bool = False,
        subtle_reversal_prompt: bool = False,
    ) -> None:
        self.mask_text_hop_roles = bool(mask_text_hop_roles)
        self.subtle_reversal_prompt = bool(subtle_reversal_prompt)

    @abstractmethod
    def build_regimes(self, num_waves: int) -> list[dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def generate_wave_scenarios(
        self,
        regime: dict[str, Any],
        count: int,
        rng: random.Random,
        split: str = "eval",
    ) -> list[IoTScenario]:
        raise NotImplementedError

    @abstractmethod
    def generate_rewired_scenarios(
        self,
        regime: dict[str, Any],
        count: int,
        rng: random.Random,
    ) -> list[IoTScenario]:
        raise NotImplementedError

    @abstractmethod
    def verify_action(self, scenario: IoTScenario, action_dict: dict[str, Any]) -> VerificationResult:
        raise NotImplementedError

    @abstractmethod
    def edge_safety_guardrail(self, scenario: IoTScenario) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def get_action_schema_hint(self) -> str:
        raise NotImplementedError
