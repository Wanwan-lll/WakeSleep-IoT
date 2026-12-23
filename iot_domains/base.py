"""Unified Coupled Cyber-Physical Graph abstraction across multi-domain IoT subsystems."""

from __future__ import annotations

import copy
import json
import math
import random
import re
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any

from common.env_resolver import strip_thinking

IOT_EXPERT_SYSTEM_PROMPT = (
    "You are an autonomous cyber-physical IoT edge controller. "
    "Analyze the coupled node telemetry, physical topology edges, and active operational regime. "
    "Output ONLY a compact valid JSON object specifying the required control parameters."
)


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


def extract_json_action(raw_text: str) -> dict[str, Any]:
    """Robustly parse JSON control payload from model output."""
    cleaned = strip_thinking(raw_text)
    m_block = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cand = m_block.group(1) if m_block else cleaned

    # Try full parse first
    try:
        obj = json.loads(cand)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # Balanced-brace scan from first '{'
    start = cand.find("{")
    if start != -1:
        depth = 0
        for idx in range(start, len(cand)):
            ch = cand[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(cand[start : idx + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        break
    return {}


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


def locate_prompt_spans(
    tokenizer: Any,
    formatted_chat_text: str,
    num_nodes: int,
    max_nodes: int = 12,
    max_len: int = 2048,
) -> tuple[list[tuple[int, int]], tuple[int, int], int]:
    """Locate token index spans [start, end) for [REGIME] and each [NODE_i] block."""
    # Find char offsets first
    reg_s = formatted_chat_text.find("[REGIME]")
    reg_e = formatted_chat_text.find("[/REGIME]")
    if reg_e != -1:
        reg_e += len("[/REGIME]")

    char_nodes: list[tuple[int, int]] = []
    for i in range(min(num_nodes, max_nodes)):
        tag_s = f"[NODE_{i}]"
        tag_e = f"[/NODE_{i}]"
        cs = formatted_chat_text.find(tag_s)
        ce = formatted_chat_text.find(tag_e)
        if cs != -1 and ce != -1:
            char_nodes.append((cs, ce + len(tag_e)))
        else:
            char_nodes.append((-1, -1))

    try:
        enc = tokenizer(
            formatted_chat_text,
            return_offsets_mapping=True,
            truncation=True,
            max_length=max_len,
            add_special_tokens=False,
        )
        offsets = enc["offset_mapping"]
        seq_len = len(enc["input_ids"])
    except Exception:  # noqa: BLE001
        seq_len = len(
            tokenizer(formatted_chat_text, truncation=True, max_length=max_len, add_special_tokens=False)["input_ids"]
        )
        offsets = []

    if offsets and len(offsets) == seq_len:
        def _char_to_tok(cs: int, ce: int) -> tuple[int, int]:
            if cs < 0 or ce <= cs:
                return (max(0, seq_len - 4), max(1, seq_len - 1))
            tok_idxs = [
                ti for ti, (os_, oe_) in enumerate(offsets)
                if oe_ > cs and os_ < ce and oe_ > os_
            ]
            if not tok_idxs:
                return (max(0, seq_len - 4), max(1, seq_len - 1))
            return (tok_idxs[0], tok_idxs[-1] + 1)

        reg_span = _char_to_tok(reg_s, reg_e)
        node_spans = [_char_to_tok(cs, ce) for cs, ce in char_nodes]
    else:
        total_chars = max(1, len(formatted_chat_text))

        def _ratio_to_tok(cs: int, ce: int) -> tuple[int, int]:
            if cs < 0 or ce <= cs:
                return (0, min(seq_len, 8))
            ts = max(0, min(seq_len - 1, int(cs / total_chars * seq_len)))
            te = max(ts + 1, min(seq_len, int(ce / total_chars * seq_len)))
            return (ts, te)

        reg_span = _ratio_to_tok(reg_s, reg_e)
        node_spans = [_ratio_to_tok(cs, ce) for cs, ce in char_nodes]

    while len(node_spans) < max_nodes:
        node_spans.append((0, 0))
    return node_spans, reg_span, seq_len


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

    def project_action_envelope(
        self,
        scenario: IoTScenario,
        action_dict: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        """Closed-form deterministic hardware envelope projection Pi_{U(omega_t)}(a_hat)."""
        return copy.deepcopy(action_dict), False

    @abstractmethod
    def edge_safety_guardrail(self, scenario: IoTScenario) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def make_single_node_probe_action(
        self,
        scenario: IoTScenario,
        full_action: dict[str, Any],
    ) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def synthesize_sleep_perturbations(
        self,
        scenario: IoTScenario,
        regime: dict[str, Any],
        rng: random.Random,
        k: int = 2,
    ) -> list[IoTScenario]:
        raise NotImplementedError

    @abstractmethod
    def get_action_schema_hint(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def get_regime_notice(self, regime: dict[str, Any]) -> str:
        raise NotImplementedError
