"""Input-Side Topology-Aware Graph-to-Token Prefix Encoder (LLaVA-Style Prefix GNN)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from iot_domains.base import IoTScenario

NODE_FEAT_DIM = 16
MEC_HOST_MAP = (0, 0, 0, 1, 0, 1, 1, 1)


def _compute_physics_sensitivity_matrix(sc: IoTScenario, max_nodes: int) -> list[list[float]]:
    """Compute dimensionless operating-point physical sensitivity edges e_ij(s_t) from observables."""
    n = min(sc.num_nodes, max_nodes)
    reg = sc.meta.get("regime", {})
    dom = sc.domain
    mat = [[0.0] * n for _ in range(n)]

    if dom == "telecom_oran":
        for i in range(n):
            st_i = sc.node_states[i] if i < len(sc.node_states) else {}
            sinr_i = max(1.0, float(st_i.get("init_sinr_db", 8.0)))
            urllc_i = max(1.5, float(st_i.get("init_urllc_ms", 5.0)))
            rho_i = max(0.1, min(0.94, 1.0 - 1.4 / urllc_i))
            q_i = min(8.0, 0.15 / ((1.0 - rho_i) ** 2))
            for j in range(n):
                if i == j:
                    continue
                a_ij = float(sc.adjacency[i][j])
                if a_ij > 1e-4:
                    st_j = sc.node_states[j] if j < len(sc.node_states) else {}
                    tx_j = float(st_j.get("tx_dbm", 26.0))
                    mat[i][j] = a_ij * (0.5 + 0.35 * max(0.0, tx_j - 18.0) / (sinr_i + 2.0) + 0.15 * q_i)
    elif dom == "edge_mec_k8s":
        used_host = [0.0, 0.0]
        host_of = [0] * n
        for i in range(n):
            st_i = sc.node_states[i] if i < len(sc.node_states) else {}
            sid = int(st_i.get("service_id", i))
            hid = int(MEC_HOST_MAP[sid]) if 0 <= sid < len(MEC_HOST_MAP) else 0
            host_of[i] = hid
            used_host[hid] += float(st_i.get("replicas", 2)) * float(st_i.get("mem_gi", 2.2)) * 0.45
        cap_gi = float(reg.get("host_mem_cap_gi", 23.0))
        c_host = [min(2.0, 2.5 / max(0.5, cap_gi - u)) for u in used_host]
        for i in range(n):
            st_i = sc.node_states[i] if i < len(sc.node_states) else {}
            rho_i = max(0.1, min(0.94, float(st_i.get("init_cpu", 50.0)) / 100.0))
            q_i = min(8.0, 0.12 / ((1.0 - rho_i) ** 2))
            for j in range(n):
                if i == j:
                    continue
                a_ij = float(sc.adjacency[i][j])
                dag_term = a_ij * (0.55 + 0.45 * q_i) if a_ij > 1e-4 else 0.0
                host_term = 0.30 * c_host[host_of[i]] if host_of[i] == host_of[j] else 0.0
                mat[i][j] = dag_term + host_term
    else:  # industrial_microgrid
        for i in range(n):
            st_i = sc.node_states[i] if i < len(sc.node_states) else {}
            v_i = max(0.82, float(st_i.get("init_v", 1.0)))
            for j in range(n):
                if i == j:
                    continue
                a_ij = float(sc.adjacency[i][j])
                if a_ij > 1e-4:
                    st_j = sc.node_states[j] if j < len(sc.node_states) else {}
                    s_max = max(100.0, float(st_j.get("s_max_kva", 260.0)))
                    s_sq = float(st_j.get("bess_p_kw", 0.0)) ** 2 + float(st_j.get("inv_q_kvar", 0.0)) ** 2
                    p_load_j = abs(
                        float(st_j.get("pv_kw", 80.0))
                        - float(st_j.get("base_load_kw", 60.0))
                        - float(st_j.get("ev_demand_kw", 20.0))
                    )
                    stress_j = min(3.0, (s_sq + 0.25 * (p_load_j ** 2)) / (s_max ** 2 + 1e-3))
                    mat[i][j] = (a_ij / v_i) * (0.65 + 0.35 * (1.0 + stress_j + 6.0 * abs(v_i - 1.0)))

    pos_vals = [mat[i][j] for i in range(n) for j in range(n) if mat[i][j] > 1e-6]
    if pos_vals:
        mean_pos = sum(pos_vals) / float(len(pos_vals)) + 1e-6
        for i in range(n):
            for j in range(n):
                if mat[i][j] > 0.0:
                    mat[i][j] = min(2.0, max(0.0, mat[i][j] / mean_pos))
    return mat


def extract_scenario_graph_tensors(
    scenarios: list[IoTScenario],
    max_nodes: int = 12,
    use_physics_sensitivity: bool = True,
    mask_regime_features: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build normalized observable telemetry [B, N, 16], sensitivity/static adjacency [B, N, N], and valid_mask [B, N]."""
    bsz = len(scenarios)
    feats = torch.zeros((bsz, max_nodes, NODE_FEAT_DIM), dtype=torch.float32)
    adj_t = torch.zeros((bsz, max_nodes, max_nodes), dtype=torch.float32)
    valid_mask = torch.zeros((bsz, max_nodes), dtype=torch.bool)

    for b, sc in enumerate(scenarios):
        n = min(sc.num_nodes, max_nodes)
        reg = sc.meta.get("regime", {})
        dom = sc.domain
        dom_idx = 0 if dom == "telecom_oran" else (1 if dom == "edge_mec_k8s" else 2)
        rev_flag = 1.0 if sc.is_reversal_wave else 0.0
        eff_adj = _compute_physics_sensitivity_matrix(sc, max_nodes) if use_physics_sensitivity else sc.adjacency

        for i in range(n):
            valid_mask[b, i] = True
            row_w = [float(eff_adj[i][j]) for j in range(n)]
            for j in range(n):
                adj_t[b, i, j] = row_w[j]

            feats[b, i, dom_idx] = 1.0
            feats[b, i, 3] = float(i) / 10.0
            feats[b, i, 4] = sum(row_w) / 4.0
            feats[b, i, 5] = max(row_w) if row_w else 0.0
            feats[b, i, 6] = 0.0 if mask_regime_features else rev_flag

            st = sc.node_states[i] if i < len(sc.node_states) else {}
            if dom == "telecom_oran":
                feats[b, i, 7] = (float(st.get("tx_dbm", 26.0)) - 26.0) / 8.0
                feats[b, i, 8] = (float(st.get("tilt_deg", 6.0)) - 6.0) / 4.0
                feats[b, i, 9] = float(st.get("cio_db", 0.0)) / 4.0
                feats[b, i, 10] = float(st.get("urllc_prb", 0.4))
                feats[b, i, 11] = float(st.get("traffic", 0.4))
                feats[b, i, 12] = (float(st.get("blockage_db", 10.0)) - 10.0) / 6.0
                feats[b, i, 13] = (float(st.get("init_sinr_db", 8.0)) - 8.0) / 6.0
                feats[b, i, 14] = (float(st.get("init_urllc_ms", 5.0)) - 5.0) / 6.0
                feats[b, i, 15] = 0.0 if mask_regime_features else (float(reg.get("max_tx_dbm", 32.0)) - 32.0) / 6.0
            elif dom == "edge_mec_k8s":
                sid = int(st.get("service_id", i))
                host_id = float(MEC_HOST_MAP[sid]) if 0 <= sid < len(MEC_HOST_MAP) else 0.0
                feats[b, i, 7] = host_id
                feats[b, i, 8] = float(st.get("replicas", 2)) / 6.0
                feats[b, i, 9] = (float(st.get("mem_gi", 2.2)) - 2.2) / 2.0
                feats[b, i, 10] = (float(st.get("micro_batch", 32)) - 32.0) / 32.0
                feats[b, i, 11] = float(st.get("zstd_level", 4)) / 9.0
                feats[b, i, 12] = (float(st.get("rps", 40.0)) - 40.0) / 60.0
                feats[b, i, 13] = (float(st.get("init_cpu", 50.0)) - 50.0) / 40.0
                feats[b, i, 14] = (float(st.get("init_p99", 25.0)) - 25.0) / 25.0
                feats[b, i, 15] = 0.0 if mask_regime_features else (float(reg.get("host_mem_cap_gi", 23.0)) - 23.0) / 4.0
            else:  # industrial_microgrid
                feats[b, i, 7] = float(st.get("pv_kw", 80.0)) / 200.0
                feats[b, i, 8] = float(st.get("base_load_kw", 60.0)) / 120.0
                feats[b, i, 9] = float(st.get("ev_demand_kw", 20.0)) / 200.0
                feats[b, i, 10] = float(st.get("bess_p_kw", 0.0)) / 200.0
                feats[b, i, 11] = float(st.get("inv_q_kvar", 0.0)) / 150.0
                feats[b, i, 12] = float(st.get("pv_curtail_pct", 0.0)) / 80.0
                feats[b, i, 13] = (float(st.get("init_v", 1.0)) - 1.0) * 20.0
                feats[b, i, 14] = 0.0 if mask_regime_features else (
                    1.0 if str(reg.get("req_pcc", "grid_tied")) == "island_droop" else -1.0
                )
                feats[b, i, 15] = 0.0 if mask_regime_features else float(reg.get("max_export_kw", 250.0)) / 250.0

    return feats, adj_t, valid_mask


class TopologyGraphLayer(nn.Module):
    """Weighted message passing + topology-masked multi-head graph self-attention + SwiGLU FFN."""

    def __init__(self, d_g: int = 256, num_heads: int = 4, ablate_topology_mask: bool = False) -> None:
        super().__init__()
        self.d_g = d_g
        self.num_heads = num_heads
        self.head_dim = d_g // num_heads
        self.ablate_topology_mask = ablate_topology_mask
        assert d_g % num_heads == 0

        self.norm1 = nn.RMSNorm(d_g)
        self.msg_proj = nn.Linear(d_g, d_g, bias=False)
        self.q_proj = nn.Linear(d_g, d_g, bias=False)
        self.k_proj = nn.Linear(d_g, d_g, bias=False)
        self.v_proj = nn.Linear(d_g, d_g, bias=False)
        self.o_proj = nn.Linear(d_g, d_g, bias=False)
        self.edge_scale = nn.Parameter(torch.tensor(1.5))

        self.norm2 = nn.RMSNorm(d_g)
        self.w_gate = nn.Linear(d_g, d_g * 2, bias=False)
        self.w_up = nn.Linear(d_g, d_g * 2, bias=False)
        self.w_down = nn.Linear(d_g * 2, d_g, bias=False)

    def forward(
        self,
        h: torch.Tensor,
        adjacency: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_nodes, _ = h.shape
        x = self.norm1(h)
        eye = torch.eye(n_nodes, device=h.device, dtype=h.dtype).unsqueeze(0)
        pair_valid = valid_mask.unsqueeze(1) & valid_mask.unsqueeze(2)

        if self.ablate_topology_mask:
            # Uniform dense attention across valid nodes without A_t bias/mask
            adj_norm = pair_valid.to(dtype=h.dtype)
            adj_norm = adj_norm / adj_norm.sum(dim=-1, keepdim=True).clamp(min=1.0)
        else:
            adj_self = torch.clamp(adjacency + eye, min=0.0, max=2.0) * pair_valid.to(dtype=h.dtype)
            adj_norm = adj_self / adj_self.sum(dim=-1, keepdim=True).clamp(min=1.0)

        msg = torch.matmul(adj_norm, self.msg_proj(x))

        q = self.q_proj(x).view(bsz, n_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, n_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, n_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if self.ablate_topology_mask:
            scores = scores.masked_fill(~pair_valid.unsqueeze(1), -1e4)
        else:
            adj_plus_self = torch.clamp(adjacency + eye, min=0.0, max=2.0)
            is_edge = (adj_plus_self > 1e-4) & pair_valid
            edge_bias = self.edge_scale.to(dtype=h.dtype) * torch.log1p(adj_plus_self)
            scores = scores + edge_bias.unsqueeze(1)
            scores = scores.masked_fill(~is_edge.unsqueeze(1), -1e4)

        attn = torch.softmax(scores.float(), dim=-1).to(dtype=h.dtype)
        attn = attn * valid_mask.unsqueeze(1).unsqueeze(-1).to(dtype=h.dtype)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, n_nodes, self.d_g)

        h = h + msg + self.o_proj(ctx)
        h2 = self.norm2(h)
        h = h + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return h


class GraphToTokenPrefixEncoder(nn.Module):
    """LLaVA-style 2-layer GNN encoding node telemetry + A_t into N soft LLM prefix token embeddings."""

    def __init__(
        self,
        d_model: int,
        d_g: int = 256,
        num_gnn_layers: int = 2,
        num_heads: int = 4,
        max_nodes: int = 12,
        target_embed_rms: float = 0.02,
        ablate_topology_mask: bool = False,
        use_physics_sensitivity: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_g = d_g
        self.max_nodes = max_nodes
        self.use_physics_sensitivity = use_physics_sensitivity

        self.feat_in = nn.Sequential(
            nn.Linear(NODE_FEAT_DIM, d_g, bias=True),
            nn.SiLU(),
            nn.Linear(d_g, d_g, bias=True),
        )
        self.node_id_emb = nn.Embedding(max_nodes, d_g)

        self.gnn_layers = nn.ModuleList(
            [
                TopologyGraphLayer(d_g=d_g, num_heads=num_heads, ablate_topology_mask=ablate_topology_mask)
                for _ in range(max(1, num_gnn_layers))
            ]
        )

        # Detached white-box topological diagnostic probes (zero gradient into GNN/LLM!)
        self.probe_root = nn.Sequential(
            nn.Linear(d_g, 64, bias=True),
            nn.SiLU(),
            nn.Linear(64, 1, bias=True),
        )
        self.probe_cascade = nn.Sequential(
            nn.Linear(d_g, 64, bias=True),
            nn.SiLU(),
            nn.Linear(64, 1, bias=True),
        )

        # Compact 1.1M-param bottleneck projector + gated gentle warm-start (~5% RMS at init)
        self.projector = nn.Sequential(
            nn.Linear(d_g, d_g, bias=False),
            nn.SiLU(),
            nn.Linear(d_g, d_model, bias=False),
            nn.RMSNorm(d_model),
        )
        self.gate_logit = nn.Parameter(torch.tensor(0.05))
        self.register_buffer("base_embed_rms", torch.tensor(float(max(1e-3, target_embed_rms))))

    def probe_parameters(self) -> list[nn.Parameter]:
        return list(self.probe_root.parameters()) + list(self.probe_cascade.parameters())

    def trunk_parameters(self) -> list[nn.Parameter]:
        probe_ids = {id(p) for p in self.probe_parameters()}
        return [p for p in self.parameters() if id(p) not in probe_ids]

    def forward(
        self,
        node_feats: torch.Tensor,
        adjacency: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        bsz, n_max, _ = node_feats.shape
        dev = self.feat_in[0].weight.device
        dt = self.feat_in[0].weight.dtype

        x = node_feats.to(device=dev, dtype=dt)
        adj = adjacency.to(device=dev, dtype=dt)
        vm = valid_mask.to(device=dev)

        node_ids = torch.arange(n_max, device=dev).unsqueeze(0).expand(bsz, n_max)
        h = self.feat_in(x) + self.node_id_emb(node_ids).to(dtype=dt)

        h_hop1 = None
        for idx, layer in enumerate(self.gnn_layers):
            h = layer(h, adj, vm)
            if idx == 0:
                h_hop1 = h
        if h_hop1 is None:
            h_hop1 = h

        # Detached white-box diagnostic probes
        root_logits = self.probe_root(h_hop1.detach()).squeeze(-1)
        cascade_logits = self.probe_cascade(h.detach()).squeeze(-1)

        scale = torch.tanh(self.gate_logit).to(dtype=dt) * self.base_embed_rms.to(device=dev, dtype=dt)
        prefix_embeds = self.projector(h) * scale
        return {
            "prefix_embeds": prefix_embeds,
            "root_logits": root_logits,
            "cascade_logits": cascade_logits,
        }
