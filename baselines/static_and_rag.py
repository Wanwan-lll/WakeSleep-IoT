"""Baselines Group 1: Frozen Base (8B/4B), Hybrid-RAG (ORANSight-style), and HippoRAG 2 (PPR)."""

from __future__ import annotations

import gc
import json
import math
import re
from collections import Counter
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from baselines.common_eval import (
    BaselineMetricsAccumulator,
    collect_wave_scenarios,
    run_final_public_and_rewire_eval,
)
from common.env_resolver import resolve_model_path
from common.metrics_tracker import GPUEnergyProfiler, aggregate_per_domain_runs, snapshot_layer_weights
from core.model_wrapper import EdgeExpertLLMWrapper
from core.sleep_trainer import DOMAINS, evaluate_scenarios_batch
from iot_domains.benchmark_loader import build_domain_registry

TOKEN_RE = re.compile(r"[a-z0-9_.-]+")


def _tokenize_bm25(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class HybridBM25EmbedStore:
    """0.65 * BM25 + 0.35 * frozen get_input_embeddings() mean-pooled cosine (no bge-m3/faiss)."""

    def __init__(self, wrapper: EdgeExpertLLMWrapper) -> None:
        self.wrapper = wrapper
        self.docs: list[str] = []
        self.doc_tokens: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.df: Counter[str] = Counter()
        self.embeds: list[torch.Tensor] = []

    @torch.no_grad()
    def _embed_text(self, text: str) -> torch.Tensor:
        ids = self.wrapper.tokenizer(
            text, truncation=True, max_length=256, return_tensors="pt"
        )["input_ids"].to(self.wrapper.device)
        emb_layer = self.wrapper.model.get_input_embeddings()
        vec = emb_layer(ids).float().mean(dim=1).squeeze(0)
        return F.normalize(vec, dim=-1).cpu()

    def add_document(self, text: str) -> None:
        toks = _tokenize_bm25(text)
        tf = Counter(toks)
        self.docs.append(text)
        self.doc_tokens.append(tf)
        self.doc_lens.append(max(1, len(toks)))
        for k in tf:
            self.df[k] += 1
        self.embeds.append(self._embed_text(text))

    def retrieve(self, query: str, top_k: int = 5) -> str:
        if not self.docs:
            return ""
        n_docs = len(self.docs)
        avg_dl = sum(self.doc_lens) / float(n_docs)
        q_toks = _tokenize_bm25(query)
        k1, b = 1.5, 0.75

        bm25_scores = np.zeros(n_docs, dtype=np.float64)
        for i in range(n_docs):
            tf_d = self.doc_tokens[i]
            dl = self.doc_lens[i]
            s = 0.0
            for qt in q_toks:
                if qt not in tf_d:
                    continue
                df_t = self.df[qt]
                idf = math.log((n_docs - df_t + 0.5) / (df_t + 0.5) + 1.0)
                f = tf_d[qt]
                s += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(1.0, avg_dl)))
            bm25_scores[i] = s

        if bm25_scores.max() > 0:
            bm25_scores /= bm25_scores.max()

        q_emb = self._embed_text(query)
        mat = torch.stack(self.embeds, dim=0)
        cos_scores = torch.matmul(mat, q_emb).numpy()
        cos_scores = np.clip((cos_scores + 1.0) * 0.5, 0.0, 1.0)

        comb = 0.65 * bm25_scores + 0.35 * cos_scores
        top_idxs = np.argsort(-comb)[:top_k]
        return "\n".join(self.docs[int(i)] for i in top_idxs)


class HippoRAG2PPRStore:
    """Entity-Document Personalized PageRank retrieval (pure NumPy, zero external graph DB)."""

    def __init__(self) -> None:
        self.docs: list[str] = []
        self.doc_entities: list[set[str]] = []
        self.ent_to_docs: dict[str, set[int]] = {}

    def add_document(self, text: str) -> None:
        doc_id = len(self.docs)
        ents = set(re.findall(r"(?:RAN_W\d+_\w+|MEC_W\d+_\w+|GRID_W\d+_\w+|cell=\d+|svc=\d+|bus=\d+|r16_static|r19_cho|mtls13_strict|quic_zero_rtt|grid_tied|island_droop)", text))
        if not ents:
            ents = set(_tokenize_bm25(text)[:12])
        self.docs.append(text)
        self.doc_entities.append(ents)
        for e in ents:
            self.ent_to_docs.setdefault(e, set()).add(doc_id)

    def retrieve(self, query: str, top_k: int = 5) -> str:
        if not self.docs:
            return ""
        q_ents = set(re.findall(r"(?:RAN_W\d+_\w+|MEC_W\d+_\w+|GRID_W\d+_\w+|cell=\d+|svc=\d+|bus=\d+|r16_static|r19_cho|mtls13_strict|quic_zero_rtt|grid_tied|island_droop)", query))
        if not q_ents:
            q_ents = set(_tokenize_bm25(query)[:12])

        n_docs = len(self.docs)
        p0 = np.zeros(n_docs, dtype=np.float64)
        for e in q_ents:
            for d in self.ent_to_docs.get(e, ()):
                p0[d] += 1.0
        if p0.sum() <= 0:
            p0[:] = 1.0 / float(n_docs)
        else:
            p0 /= p0.sum()

        # Build normalized doc-doc transition via shared entities
        trans = np.zeros((n_docs, n_docs), dtype=np.float64)
        for i in range(n_docs):
            for j in range(n_docs):
                shared = len(self.doc_entities[i] & self.doc_entities[j])
                if shared > 0:
                    trans[i, j] = float(shared)
            rs = trans[i].sum()
            if rs > 0:
                trans[i] /= rs
            else:
                trans[i] = 1.0 / float(n_docs)

        # 8-step Personalized PageRank
        alpha = 0.85
        r = p0.copy()
        for _ in range(8):
            r = (1.0 - alpha) * p0 + alpha * (trans.T @ r)
        top_idxs = np.argsort(-r)[:top_k]
        return "\n".join(self.docs[int(i)] for i in top_idxs)


def run_static_or_rag_baseline(
    cfg: dict[str, Any],
    benchmarks: dict[str, Any],
    mode: str,
    method_key: str,
    display_name: str,
    backbone_key: str = "qwen3_8b",
    device: str = "cuda:0",
    per_domain_deploy: bool = False,
    domains_subset: list[str] | None = None,
) -> dict[str, Any]:
    # Stateful RAG stores isolate domain logs per deployment; frozen baselines are stateless
    if per_domain_deploy and domains_subset is None and method_key in ("hybrid_rag", "hipporag2"):
        sub_runs = [
            run_static_or_rag_baseline(
                cfg=cfg,
                benchmarks=benchmarks,
                mode=mode,
                method_key=f"{method_key}_{dom}",
                display_name=f"{display_name} [{dom}]",
                backbone_key=backbone_key,
                device=device,
                per_domain_deploy=False,
                domains_subset=[dom],
            )
            for dom in DOMAINS
        ]
        return aggregate_per_domain_runs(sub_runs, display_name, method_key)

    active_domains = list(domains_subset) if domains_subset is not None else list(DOMAINS)
    mode_cfg = cfg["modes"][mode]
    num_waves = int(mode_cfg["num_waves"])
    batch_size = int(mode_cfg["batch_size"])
    max_in_tok = int(mode_cfg["max_input_tokens"])
    max_new_tok = int(mode_cfg["max_new_tokens"])

    model_path = resolve_model_path(backbone_key, cfg=cfg)
    wrapper = EdgeExpertLLMWrapper(model_path, device=device)
    registry = build_domain_registry()

    n_layers = wrapper.num_layers()
    drift_layers = [max(2, n_layers // 2), n_layers - 2]
    ref_snap = snapshot_layer_weights(wrapper.model, drift_layers)

    rag_store: Any = None
    if method_key.startswith("hybrid_rag"):
        rag_store = HybridBM25EmbedStore(wrapper)
    elif method_key.startswith("hipporag2"):
        rag_store = HippoRAG2PPRStore()

    acc = BaselineMetricsAccumulator(method_key, display_name)

    with GPUEnergyProfiler() as energy_prof:
        for w_idx in range(num_waves):
            wave_num = w_idx + 1
            wake_sc = collect_wave_scenarios(benchmarks, w_idx, "wake_scenarios", domains=active_domains)
            acc.record_wake_traffic(wake_sc, upload_fraction=1.0 if rag_store is not None else 0.0)

            if rag_store is not None:
                # Append regime notice & daytime guardrail fixes (stale history persists in store!)
                for dom in active_domains:
                    reg = benchmarks["domains"][dom][w_idx]["regime"]
                    rag_store.add_document(registry[dom].get_regime_notice(reg))
                for sc in wake_sc:
                    g = registry[sc.domain].edge_safety_guardrail(sc)
                    rag_store.add_document(
                        f"[{sc.domain} {sc.regime_id}] Single-node JSON control example: "
                        f"{json.dumps(g, separators=(',', ':'), ensure_ascii=False)}"
                    )

            eval_sc = collect_wave_scenarios(benchmarks, w_idx, "eval_scenarios", domains=active_domains)
            ctx_list = (
                [
                    "Retrieved Runbook Snippets (return ONLY one compact single-line JSON matching Required Output JSON Schema):\n"
                    + rag_store.retrieve(sc.prompt_text, top_k=5)
                    for sc in eval_sc
                ]
                if rag_store is not None
                else None
            )
            eval_res = evaluate_scenarios_batch(
                wrapper,
                registry,
                eval_sc,
                extra_contexts=ctx_list,
                batch_size=batch_size,
                max_new_tokens=max_new_tok,
                max_input_tokens=max_in_tok,
            )
            acc.record_wave_eval(wave_num, eval_sc, eval_res)

        rewired_sc = []
        for dom in active_domains:
            rewired_sc.extend(benchmarks["rewired"][dom])
        rw_ctx = (
            [
                "Retrieved Runbook Snippets (return ONLY one compact single-line JSON matching Required Output JSON Schema):\n"
                + rag_store.retrieve(str(d["prompt_text"]), top_k=5)
                for d in rewired_sc
            ]
            if rag_store is not None
            else None
        )
        rewire_res, oran_acc, rca_acc, mmlu_acc, ifeval_acc, drift = run_final_public_and_rewire_eval(
            wrapper,
            registry,
            benchmarks,
            mode_cfg,
            ref_snap,
            drift_layers,
            rewired_contexts=rw_ctx,
            domains=active_domains,
        )

    wrapper.release()
    gc.collect()
    return acc.finalize(rewire_res, oran_acc, rca_acc, mmlu_acc, ifeval_acc, drift, energy_prof)
