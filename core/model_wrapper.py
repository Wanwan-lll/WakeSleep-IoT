"""Unified Edge Expert LLM wrapper with Graph-to-Token Prefix and VRAM-safe Chunked CE + Top-64 KL."""

from __future__ import annotations

import gc
import math
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import StoppingCriteria, StoppingCriteriaList

from common.env_resolver import format_chat_prompt, load_hf_model_and_tokenizer, strip_thinking
from common.metrics_tracker import LatencyTracker
from core.graph_prefix import GraphToTokenPrefixEncoder, extract_scenario_graph_tensors
from iot_domains.base import IOT_EXPERT_SYSTEM_PROMPT, IoTScenario
from iot_domains.public_verifiers import evaluate_mcqa_item, format_mcqa_prompt, verify_ifeval_item

MCQA_SYSTEM_PROMPT = (
    "You are a technical engineering expert. "
    "Answer the multiple-choice question by outputting ONLY the single capital option letter."
)


class _JsonBalancedStoppingCriteria(StoppingCriteria):
    """Stop batched Wake generation as soon as every sequence closes its top-level JSON object."""

    def __init__(self, tokenizer: Any, prompt_len: int, batch_size: int) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.prompt_len = int(prompt_len)
        eos = getattr(tokenizer, "eos_token_id", None)
        if isinstance(eos, (list, tuple, set)):
            self.eos_ids = {int(e) for e in eos if e is not None}
        elif eos is not None:
            self.eos_ids = {int(eos)}
        else:
            self.eos_ids = set()
        self.done = [False] * batch_size
        self.started = [False] * batch_size
        self.depth = [0] * batch_size
        self.in_str = [False] * batch_size
        self.esc = [False] * batch_size
        self.seen_toks = [0] * batch_size

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> torch.BoolTensor:
        bsz = int(input_ids.shape[0])
        gen_len = int(input_ids.shape[1]) - self.prompt_len
        if gen_len <= 0:
            return torch.zeros((bsz,), dtype=torch.bool, device=input_ids.device)
        for b in range(min(bsz, len(self.done))):
            if self.done[b]:
                continue
            prev = self.seen_toks[b]
            if gen_len <= prev:
                continue
            new_ids = input_ids[b, self.prompt_len + prev : self.prompt_len + gen_len].tolist()
            self.seen_toks[b] = gen_len
            if self.eos_ids and any(int(tid) in self.eos_ids for tid in new_ids):
                self.done[b] = True
                continue
            piece = self.tokenizer.decode(new_ids, skip_special_tokens=True)
            for ch in piece:
                if not self.started[b]:
                    if ch == "{":
                        self.started[b] = True
                        self.depth[b] = 1
                    continue
                if self.esc[b]:
                    self.esc[b] = False
                    continue
                if ch == "\\" and self.in_str[b]:
                    self.esc[b] = True
                    continue
                if ch == '"':
                    self.in_str[b] = not self.in_str[b]
                    continue
                if self.in_str[b]:
                    continue
                if ch == "{":
                    self.depth[b] += 1
                elif ch == "}":
                    self.depth[b] -= 1
                    if self.depth[b] <= 0:
                        self.done[b] = True
                        break
        flags = self.done[:bsz] + [False] * max(0, bsz - len(self.done))
        return torch.tensor(flags, dtype=torch.bool, device=input_ids.device)


def forward_last_hidden(
    model: Any,
    input_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    inputs_embeds: torch.Tensor | None = None,
) -> tuple[torch.Tensor, nn.Module]:
    """Run base transformer without materializing full-vocab logits; return (last_hidden, lm_head)."""
    kw: dict[str, Any] = {"attention_mask": attention_mask, "use_cache": False}
    if inputs_embeds is not None:
        kw["inputs_embeds"] = inputs_embeds
    else:
        kw["input_ids"] = input_ids

    if hasattr(model, "model") and hasattr(model, "lm_head"):
        out = model.model(**kw)
        return out.last_hidden_state, model.lm_head
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        inner = model.base_model.model
        out = inner.model(**kw)
        return out.last_hidden_state, inner.lm_head
    out = model(**kw, output_hidden_states=True)
    return out.hidden_states[-1], model.get_output_embeddings()


def compute_chunked_ce_loss(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """VRAM-safe causal NTP loss on token IDs (used by baselines & anchor replay)."""
    h_last, lm_head = forward_last_hidden(model, input_ids=input_ids, attention_mask=attention_mask)
    shift_h = h_last[:, :-1, :]
    shift_y = labels[:, 1:]

    mask = shift_y != -100
    if not bool(mask.any().item()):
        return h_last.sum() * 0.0, h_last

    sel_h = shift_h[mask]
    sel_y = shift_y[mask]
    total_tokens = sel_y.shape[0]
    loss_acc = sel_h.new_zeros((), dtype=torch.float32)

    for start in range(0, total_tokens, chunk_size):
        end = min(total_tokens, start + chunk_size)
        logits_chunk = lm_head(sel_h[start:end]).float()
        ce = F.cross_entropy(logits_chunk, sel_y[start:end], reduction="sum")
        loss_acc = loss_acc + ce

    return loss_acc / float(total_tokens), h_last


class EdgeExpertLLMWrapper:
    """Manages Edge LLM backbone (Qwen3-8B / Qwen3-4B) + optional Graph-to-Token Prefix Encoder."""

    def __init__(self, model_path: str, device: str = "cuda:0") -> None:
        self.model_path = model_path
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model, self.tokenizer = load_hf_model_and_tokenizer(model_path, device=self.device)
        self.graph_prefix: GraphToTokenPrefixEncoder | None = None

    def num_layers(self) -> int:
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return len(self.model.model.layers)
        if hasattr(self.model, "base_model") and hasattr(self.model.base_model, "model"):
            return len(self.model.base_model.model.model.layers)
        return 36

    def hidden_size(self) -> int:
        return int(getattr(self.model.config, "hidden_size", 4096))

    @torch.no_grad()
    def measure_input_embed_rms(self) -> float:
        emb_w = self.model.get_input_embeddings().weight.detach().float()
        rms = float(torch.sqrt(torch.mean(emb_w * emb_w)).item())
        return max(1e-3, rms)

    def release(self) -> None:
        self.graph_prefix = None
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def build_chat_text(self, user_prompt: str, system_prompt: str | None = None) -> str:
        return format_chat_prompt(self.tokenizer, user_prompt, system_prompt=system_prompt)

    def _split_chat_prompt_ids(self, chat_text: str, max_p_len: int) -> tuple[list[int], list[int]]:
        """Split formatted chat prompt after '<|im_start|>user\\n' so Position 0 stays intact."""
        marker = "<|im_start|>user\n"
        pos = chat_text.find(marker)
        if pos != -1:
            cut = pos + len(marker)
            head_ids = self.tokenizer(chat_text[:cut], truncation=False, add_special_tokens=False)["input_ids"]
            body_max = max(64, max_p_len - len(head_ids))
            body_ids = self.tokenizer(chat_text[cut:], truncation=True, max_length=body_max, add_special_tokens=False)["input_ids"]
            return head_ids, body_ids
        all_ids = self.tokenizer(chat_text, truncation=True, max_length=max(64, max_p_len), add_special_tokens=False)["input_ids"]
        return all_ids[:1], all_ids[1:]

    def _encode_prompt_and_target(
        self,
        prompt_text: str,
        target_text: str,
        system_prompt: str | None,
        max_len: int = 2048,
        reserve_prefix: int = 0,
    ) -> tuple[list[int], list[int], int]:
        chat_p = self.build_chat_text(prompt_text, system_prompt=system_prompt)
        eos = self.tokenizer.eos_token or ""
        t_ids = self.tokenizer(target_text + eos, truncation=True, max_length=384, add_special_tokens=False)["input_ids"]
        max_p_len = max(128, max_len - reserve_prefix - len(t_ids))
        p_ids = self.tokenizer(chat_p, truncation=True, max_length=max_p_len, add_special_tokens=False)["input_ids"]
        full_ids = p_ids + t_ids
        labels = [-100] * len(p_ids) + t_ids
        return full_ids, labels, len(t_ids)

    def collate_sft_batch(
        self,
        prompts: list[str],
        targets: list[str],
        system_prompt: str | None = IOT_EXPERT_SYSTEM_PROMPT,
        max_len: int = 2048,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
        """Right-padded token-ID SFT collation (used by baselines & anchor replay)."""
        pad_id = int(self.tokenizer.pad_token_id)
        rows_ids, rows_lbl, chat_texts = [], [], []
        for p, t in zip(prompts, targets):
            chat_texts.append(self.build_chat_text(p, system_prompt=system_prompt))
            ids, lbl, _ = self._encode_prompt_and_target(p, t, system_prompt, max_len=max_len)
            rows_ids.append(ids)
            rows_lbl.append(lbl)

        max_l = max(len(x) for x in rows_ids)
        input_ids = torch.full((len(rows_ids), max_l), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(rows_ids), max_l), dtype=torch.long)
        labels = torch.full((len(rows_ids), max_l), -100, dtype=torch.long)
        for b, (ids, lbl) in enumerate(zip(rows_ids, rows_lbl)):
            L = len(ids)
            input_ids[b, :L] = torch.tensor(ids, dtype=torch.long)
            attn_mask[b, :L] = 1
            labels[b, :L] = torch.tensor(lbl, dtype=torch.long)
        return (
            input_ids.to(self.device),
            attn_mask.to(self.device),
            labels.to(self.device),
            chat_texts,
        )

    @torch.no_grad()
    def extract_context_teacher_topk(
        self,
        context_prompts: list[str],
        targets: list[str],
        system_prompt: str | None = IOT_EXPERT_SYSTEM_PROMPT,
        topk: int = 64,
        temp: float = 1.5,
        max_len: int = 2048,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Extract Top-K next-token distributions at target action tokens from full-context prompts."""
        self.model.eval()
        out_list: list[tuple[torch.Tensor, torch.Tensor]] = []
        for cp, tgt in zip(context_prompts, targets):
            full_ids, labels, n_tgt = self._encode_prompt_and_target(cp, tgt, system_prompt, max_len=max_len)
            inp = torch.tensor([full_ids], device=self.device, dtype=torch.long)
            amask = torch.ones_like(inp)
            lbl = torch.tensor([labels], device=self.device, dtype=torch.long)
            h_last, lm_head = forward_last_hidden(self.model, input_ids=inp, attention_mask=amask)
            shift_h = h_last[:, :-1, :]
            shift_y = lbl[:, 1:]
            sel_h = shift_h[shift_y != -100]  # [n_tgt, D]
            if sel_h.shape[0] == 0:
                out_list.append((torch.empty((0, topk), dtype=torch.int32), torch.empty((0, topk), dtype=torch.float16)))
                continue
            logits = lm_head(sel_h).float() / float(temp)
            probs = torch.softmax(logits, dim=-1)
            tk_probs, tk_idx = torch.topk(probs, k=min(topk, probs.shape[-1]), dim=-1)
            tk_probs = tk_probs / tk_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            out_list.append((tk_idx.to(dtype=torch.int32).cpu(), tk_probs.to(dtype=torch.float16).cpu()))
        return out_list

    def forward_prefix_ce_and_kl(
        self,
        scenarios: list[IoTScenario],
        prompts: list[str],
        targets: list[str],
        teacher_topk_batch: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        kl_weight: float = 0.35,
        kl_temp: float = 1.5,
        max_len: int = 2048,
        max_nodes: int = 12,
        chunk_size: int = 256,
        system_prompt: str | None = IOT_EXPERT_SYSTEM_PROMPT,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute VRAM-safe Chunked CE + Top-64 Context KL (with Graph-to-Token Prefix) + detached probe loss."""
        emb_layer = self.model.get_input_embeddings()
        pad_id = int(self.tokenizer.pad_token_id)
        pad_emb = emb_layer(torch.tensor([pad_id], device=self.device, dtype=torch.long)).squeeze(0).detach()

        prefix_out: dict[str, torch.Tensor] | None = None
        if self.graph_prefix is not None:
            use_sens = bool(getattr(self.graph_prefix, "use_physics_sensitivity", True))
            n_feats, adj_t, v_mask = extract_scenario_graph_tensors(
                scenarios, max_nodes=max_nodes, use_physics_sensitivity=use_sens
            )
            prefix_out = self.graph_prefix(n_feats, adj_t, v_mask)
            prefix_embeds = prefix_out["prefix_embeds"]  # [B, max_nodes, D]
        else:
            prefix_embeds = None

        row_embeds: list[torch.Tensor] = []
        row_labels: list[list[int]] = []
        row_lengths: list[int] = []
        aligned_tk_idx: list[torch.Tensor] = []
        aligned_tk_prob: list[torch.Tensor] = []

        for b, (sc, pr, tgt) in enumerate(zip(scenarios, prompts, targets)):
            n_pref = sc.num_nodes if prefix_embeds is not None else 0
            if prefix_embeds is not None:
                chat_p = self.build_chat_text(pr, system_prompt=system_prompt)
                eos = self.tokenizer.eos_token or ""
                t_ids = self.tokenizer(tgt + eos, truncation=True, max_length=384, add_special_tokens=False)["input_ids"]
                max_p_len = max(128, max_len - n_pref - len(t_ids))
                head_ids, body_ids = self._split_chat_prompt_ids(chat_p, max_p_len)
                h_emb = emb_layer(torch.tensor(head_ids, device=self.device, dtype=torch.long))
                b_emb = emb_layer(torch.tensor(body_ids + t_ids, device=self.device, dtype=torch.long))
                g_emb = prefix_embeds[b, :n_pref, :].to(dtype=h_emb.dtype)
                seq_emb = torch.cat([h_emb, g_emb, b_emb], dim=0)
                seq_lbl = ([-100] * (len(head_ids) + n_pref + len(body_ids))) + t_ids
                n_tgt = len(t_ids)
            else:
                full_ids, lbl, n_tgt = self._encode_prompt_and_target(
                    pr, tgt, system_prompt, max_len=max_len, reserve_prefix=0
                )
                ids_t = torch.tensor(full_ids, device=self.device, dtype=torch.long)
                seq_emb = emb_layer(ids_t)
                seq_lbl = lbl

            row_embeds.append(seq_emb)
            row_labels.append(seq_lbl)
            row_lengths.append(seq_emb.shape[0])

            if teacher_topk_batch is not None:
                tk_i, tk_p = teacher_topk_batch[b]
                if tk_i.shape[0] == n_tgt:
                    aligned_tk_idx.append(tk_i)
                    aligned_tk_prob.append(tk_p)
                else:
                    # Safe slice/pad guard if sequence lengths ever differ
                    m_take = min(n_tgt, tk_i.shape[0])
                    if m_take > 0:
                        aligned_tk_idx.append(tk_i[:m_take])
                        aligned_tk_prob.append(tk_p[:m_take])

        bsz = len(row_embeds)
        max_l = max(row_lengths)
        d_model = row_embeds[0].shape[-1]
        dt = row_embeds[0].dtype

        batch_embeds = pad_emb.to(dtype=dt).view(1, 1, d_model).expand(bsz, max_l, d_model).clone()
        batch_mask = torch.zeros((bsz, max_l), device=self.device, dtype=torch.long)
        batch_labels = torch.full((bsz, max_l), -100, device=self.device, dtype=torch.long)
        for b in range(bsz):
            L = row_lengths[b]
            batch_embeds[b, :L, :] = row_embeds[b]
            batch_mask[b, :L] = 1
            batch_labels[b, :L] = torch.tensor(row_labels[b], device=self.device, dtype=torch.long)

        h_last, lm_head = forward_last_hidden(self.model, attention_mask=batch_mask, inputs_embeds=batch_embeds)
        shift_h = h_last[:, :-1, :]
        shift_y = batch_labels[:, 1:]
        mask = shift_y != -100

        if not bool(mask.any().item()):
            ce_kl_loss = h_last.sum() * 0.0
        else:
            sel_h = shift_h[mask]
            sel_y = shift_y[mask]
            total_tokens = sel_y.shape[0]

            use_kl = (
                teacher_topk_batch is not None
                and len(aligned_tk_idx) == bsz
                and kl_weight > 0.0
            )
            cat_idx = torch.cat(aligned_tk_idx, dim=0).to(device=self.device, dtype=torch.long) if use_kl else None
            cat_prob = torch.cat(aligned_tk_prob, dim=0).to(device=self.device, dtype=torch.float32) if use_kl else None
            if use_kl and (cat_idx is None or cat_idx.shape[0] != total_tokens):
                use_kl = False

            ce_acc = sel_h.new_zeros((), dtype=torch.float32)
            kl_acc = sel_h.new_zeros((), dtype=torch.float32)

            for start in range(0, total_tokens, chunk_size):
                end = min(total_tokens, start + chunk_size)
                logits_chunk = lm_head(sel_h[start:end]).float()
                ce_acc = ce_acc + F.cross_entropy(logits_chunk, sel_y[start:end], reduction="sum")
                if use_kl and cat_idx is not None and cat_prob is not None:
                    log_q_t = F.log_softmax(logits_chunk / float(kl_temp), dim=-1)
                    log_q_sel = log_q_t.gather(-1, cat_idx[start:end])
                    p_t = cat_prob[start:end]
                    kl_tok = torch.sum(p_t * (torch.log(p_t.clamp(min=1e-8)) - log_q_sel), dim=-1)
                    kl_acc = kl_acc + kl_tok.sum() * (float(kl_temp) ** 2)

            ce_loss = ce_acc / float(total_tokens)
            kl_loss = (kl_acc / float(total_tokens)) if use_kl else ce_loss.new_zeros(())
            ce_kl_loss = ce_loss + float(kl_weight) * kl_loss

        # Detached white-box GNN probe supervision (zero gradient into GNN or LLM)
        probe_loss = ce_kl_loss.new_zeros(())
        if prefix_out is not None:
            r_gold_idx = torch.zeros((bsz,), device=self.device, dtype=torch.long)
            c_gold = torch.zeros((bsz, max_nodes), device=self.device, dtype=torch.float32)
            vm_f = torch.zeros((bsz, max_nodes), device=self.device, dtype=torch.float32)
            for bi, sc in enumerate(scenarios):
                n = min(sc.num_nodes, max_nodes)
                vm_f[bi, :n] = 1.0
                if sc.gt_root_nodes:
                    rn = int(sc.gt_root_nodes[0])
                    if 0 <= rn < n:
                        r_gold_idx[bi] = rn
                for cn in sc.gt_cascade_nodes:
                    if 0 <= cn < n:
                        c_gold[bi, cn] = 1.0
            r_logits = prefix_out["root_logits"].float().masked_fill(vm_f <= 0.0, -1e4)
            r_ce = F.cross_entropy(r_logits, r_gold_idx)
            pos_w = torch.tensor(3.0, device=self.device, dtype=torch.float32)
            c_bce = (
                F.binary_cross_entropy_with_logits(
                    prefix_out["cascade_logits"].float(), c_gold, pos_weight=pos_w, reduction="none"
                )
                * vm_f
            ).sum() / vm_f.sum().clamp(min=1.0)
            probe_loss = r_ce + c_bce

        return ce_kl_loss, probe_loss

    def generate_wake_actions(
        self,
        scenarios: list[IoTScenario],
        extra_contexts: list[str] | None = None,
        system_prompt: str = IOT_EXPERT_SYSTEM_PROMPT,
        batch_size: int = 16,
        max_new_tokens: int = 128,
        max_input_tokens: int = 2048,
        max_nodes: int = 12,
        do_sample: bool = False,
        temperature: float = 0.7,
        stop_on_json: bool = True,
    ) -> dict[str, Any]:
        """Batched Wake inference (with contiguous Graph-to-Token Prefix when enabled)."""
        if not scenarios:
            return {
                "texts": [],
                "root_preds": [],
                "cascade_preds": [],
                "latency": {"mean_ms": 0.0, "p50_ms": 0.0, "p99_ms": 0.0, "count": 0},
                "peak_vram_gb": 0.0,
            }

        self.model.eval()
        if self.graph_prefix is not None:
            self.graph_prefix.eval()
        old_pad_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"

        tracker = LatencyTracker()
        texts: list[str] = []
        root_preds: list[set[int]] = []
        cascade_preds: list[set[int]] = []

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "use_cache": True,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.9

        prompts = []
        for idx, sc in enumerate(scenarios):
            ctx = extra_contexts[idx] if extra_contexts is not None else ""
            p = f"Operational Context:\n{ctx.strip()}\n\n{sc.prompt_text}" if ctx.strip() else sc.prompt_text
            prompts.append(self.build_chat_text(p, system_prompt=system_prompt))

        emb_layer = self.model.get_input_embeddings()
        pad_id = int(self.tokenizer.pad_token_id)

        # Balance chunk sizes evenly to avoid small remainder batches inflating P99 latency
        n_total = len(prompts)
        n_chunks = max(1, math.ceil(n_total / float(max(1, batch_size))))
        eff_bs = max(1, math.ceil(n_total / float(n_chunks)))

        try:
            with torch.inference_mode():
                for start in range(0, n_total, eff_bs):
                    end = min(n_total, start + eff_bs)
                    chunk_txt = prompts[start:end]
                    chunk_sc = scenarios[start:end]

                    if self.graph_prefix is None:
                        enc = self.tokenizer(
                            chunk_txt, return_tensors="pt", padding=True, truncation=True, max_length=max_input_tokens
                        ).to(self.device)
                        in_len = int(enc["input_ids"].shape[1])
                        call_kwargs = dict(gen_kwargs)
                        if stop_on_json and not do_sample:
                            call_kwargs["stopping_criteria"] = StoppingCriteriaList(
                                [_JsonBalancedStoppingCriteria(self.tokenizer, in_len, len(chunk_txt))]
                            )
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        gen = self.model.generate(**enc, **call_kwargs)
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        per_item_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(chunk_txt), 1)
                        for _ in chunk_txt:
                            tracker.add(per_item_ms)
                            root_preds.append(set())
                            cascade_preds.append(set())
                        for row_i in range(gen.shape[0]):
                            dec = self.tokenizer.decode(gen[row_i, in_len:], skip_special_tokens=True)
                            texts.append(strip_thinking(dec))
                    else:
                        use_sens = bool(getattr(self.graph_prefix, "use_physics_sensitivity", True))
                        n_feats, adj_t, v_mask = extract_scenario_graph_tensors(
                            chunk_sc, max_nodes=max_nodes, use_physics_sensitivity=use_sens
                        )
                        p_out = self.graph_prefix(n_feats, adj_t, v_mask)
                        prefix_embeds = p_out["prefix_embeds"]
                        rl = torch.sigmoid(p_out["root_logits"].float()).cpu()
                        cl = torch.sigmoid(p_out["cascade_logits"].float()).cpu()

                        pad_emb = emb_layer(torch.tensor([pad_id], device=self.device, dtype=torch.long)).squeeze(0)
                        seq_rows: list[torch.Tensor] = []
                        seq_lens: list[int] = []
                        for bi, (ctext, sc) in enumerate(zip(chunk_txt, chunk_sc)):
                            n_pref = sc.num_nodes
                            max_p_len = max(64, max_input_tokens - n_pref)
                            head_ids, body_ids = self._split_chat_prompt_ids(ctext, max_p_len)
                            h_emb = emb_layer(torch.tensor(head_ids, device=self.device, dtype=torch.long))
                            b_emb = emb_layer(torch.tensor(body_ids, device=self.device, dtype=torch.long))
                            g_emb = prefix_embeds[bi, :n_pref, :].to(dtype=h_emb.dtype)
                            cat_emb = torch.cat([h_emb, g_emb, b_emb], dim=0)
                            seq_rows.append(cat_emb)
                            seq_lens.append(cat_emb.shape[0])

                            r_top = int(torch.argmax(rl[bi, :n_pref]).item())
                            root_preds.append({r_top})
                            cand_casc = sorted(
                                [
                                    (float(cl[bi, j].item()), j)
                                    for j in range(n_pref)
                                    if j != r_top and float(cl[bi, j].item()) >= 0.62
                                ],
                                reverse=True,
                            )[:2]
                            cascade_preds.append({j for _, j in cand_casc})

                        bsz_c = len(seq_rows)
                        max_l = max(seq_lens)
                        dt = seq_rows[0].dtype
                        d_model = seq_rows[0].shape[-1]
                        batch_embeds = pad_emb.to(dtype=dt).view(1, 1, d_model).expand(bsz_c, max_l, d_model).clone()
                        batch_mask = torch.zeros((bsz_c, max_l), device=self.device, dtype=torch.long)
                        for bi in range(bsz_c):
                            L = seq_lens[bi]
                            # Left-pad for batched autoregressive generation
                            batch_embeds[bi, max_l - L :, :] = seq_rows[bi]
                            batch_mask[bi, max_l - L :] = 1

                        call_kwargs = dict(gen_kwargs)
                        if stop_on_json and not do_sample:
                            call_kwargs["stopping_criteria"] = StoppingCriteriaList(
                                [_JsonBalancedStoppingCriteria(self.tokenizer, 0, len(chunk_txt))]
                            )
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        gen = self.model.generate(inputs_embeds=batch_embeds, attention_mask=batch_mask, **call_kwargs)
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        per_item_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(chunk_txt), 1)
                        for _ in chunk_txt:
                            tracker.add(per_item_ms)

                        for row_i in range(gen.shape[0]):
                            dec = self.tokenizer.decode(gen[row_i], skip_special_tokens=True)
                            texts.append(strip_thinking(dec))
        finally:
            self.tokenizer.padding_side = old_pad_side

        peak_vram = (
            round(float(max(torch.cuda.max_memory_allocated(), torch.cuda.memory_allocated())) / (1024**3), 2)
            if torch.cuda.is_available()
            else 0.0
        )
        return {
            "texts": texts,
            "root_preds": root_preds,
            "cascade_preds": cascade_preds,
            "latency": tracker.summary(),
            "peak_vram_gb": peak_vram,
        }

    def generate_texts_batched(
        self,
        user_prompts: list[str],
        system_prompt: str | None = None,
        batch_size: int = 16,
        max_new_tokens: int = 192,
        max_input_tokens: int = 1792,
        do_sample: bool = False,
        temperature: float = 0.7,
    ) -> list[str]:
        if not user_prompts:
            return []
        self.model.eval()
        old_pad = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.9

        chats = [self.build_chat_text(p, system_prompt=system_prompt) for p in user_prompts]
        outs: list[str] = []
        try:
            with torch.inference_mode():
                for start in range(0, len(chats), batch_size):
                    chunk = chats[start : start + batch_size]
                    enc = self.tokenizer(
                        chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_input_tokens
                    ).to(self.device)
                    gen = self.model.generate(**enc, **gen_kwargs)
                    in_len = enc["input_ids"].shape[1]
                    for row_i in range(gen.shape[0]):
                        dec = self.tokenizer.decode(gen[row_i, in_len:], skip_special_tokens=True)
                        outs.append(strip_thinking(dec))
        finally:
            self.tokenizer.padding_side = old_pad
        return outs

    def evaluate_mcqa(self, items: list[dict[str, Any]], batch_size: int = 16) -> float:
        if not items:
            return 0.0
        prompts = [format_mcqa_prompt(it) for it in items]
        preds = self.generate_texts_batched(
            prompts, system_prompt=MCQA_SYSTEM_PROMPT, batch_size=batch_size, max_new_tokens=160, max_input_tokens=1536
        )
        ok = sum(1 for it, p in zip(items, preds) if evaluate_mcqa_item(it, p))
        return round(float(ok) / float(len(items)), 4)

    def evaluate_ifeval(self, items: list[dict[str, Any]], batch_size: int = 12) -> float:
        if not items:
            return 0.0
        prompts = [str(it["prompt"]) for it in items]
        preds = self.generate_texts_batched(
            prompts, system_prompt=None, batch_size=batch_size, max_new_tokens=256, max_input_tokens=1536
        )
        ok = sum(1 for it, p in zip(items, preds) if verify_ifeval_item(it, p)["prompt_strict_pass"])
        return round(float(ok) / float(len(items)), 4)
