"""Use the existing Wake model, verified teacher and Sleep optimizer on a stream."""
import hashlib
import os
import random
import time
from dataclasses import replace

import numpy as np
import requests
import torch

from baselines.common_eval import sft_step_on_pairs
from common.env_resolver import load_config, resolve_model_path, strip_thinking
from common.metrics_tracker import GPUEnergyProfiler
from core.cloud_teacher_rollout import CloudTeacherTwinEngine
from core.graph_prefix import GraphToTokenPrefixEncoder
from core.model_wrapper import EdgeExpertLLMWrapper
from core.nullspace_consolidator import (
    attach_persistent_fast_policy_loras, attach_temp_nullspace_loras,
    compute_nullspace_projectors, fold_and_unwrap_loras,
)
from core.sleep_trainer import consolidate_verified_chains
from iot_domains.base import IOT_EXPERT_SYSTEM_PROMPT, extract_json_action
from iot_domains.edge_mec_k8s import EdgeMECK8sEnv
from v17.deploy import update
from v17.mec import valid
from v17.stream import encode, retention_prompts


class Teacher(CloudTeacherTwinEngine):
    """Each trajectory measures its own teacher traffic. No reuse across methods."""
    def _query_teacher(self, prompt, temp):
        if not self.cfg.get("paper_mec"):
            return super()._query_teacher(prompt, temp)
        # Continuous traffic can overload unrelated services at the same time.
        system = (
            "You supervise an eight-service MEC deployment. Check ALL eight services, "
            "including nonadjacent services. Observe CPU, P99, TLS, compression and "
            "both host memory limits. The primary is one target. Put every other "
            "necessary change in neighbor_adjustments with quoted numeric keys. "
            "Keep earlier successful adjustments when revising a proposal. "
            "The simulation allows 1..12 replicas. Use more than five if needed. "
            "Keep the three required explanations short and the action JSON compact. "
            "Use only the changed fields for each additional service."
        )
        style = self.cfg.get("teacher_style", 0)
        if style:
            system += (
                " Inspect service IDs 0 through 7 individually. Include EVERY overloaded "
                "service in one proposal even if not on the primary service's path. "
                "For a saturated CPU, estimate new capacity from rps, not the capped utilization. "
                "Do not repeat a rejected proposal. Keep each explanation under 30 words."
            )
        if style >= 2:
            system += (
                " Budget host memory jointly. For every still-overloaded service increase "
                "its own replica count, adjusting batch and memory as needed. "
                "Omit unchanged fields. Do not wrap the JSON in Markdown."
            )
        return self._query_http_teacher([dict(role="system", content=system),
                                         dict(role="user", content=prompt)], temp)

    def _load_bank(self):
        self.tx = self.rx = self.responses = 0

    def _append_bank(self, rec):
        with self._lock:
            self._cache[rec["scenario_id"]] = rec

    def _meter(self, response, **kwargs):
        body = response.request.body or b""
        with self._lock:
            self.tx += len(body if isinstance(body, bytes) else body.encode())
            self.rx += len(response.content)
            self.responses += int(response.ok)

    def _get_session(self):
        session = super()._get_session()
        session.hooks["response"] = [self._meter]
        return session


class Engine:
    def __init__(self, method, seed, url, folder, mode, paper=None):
        self.method, self.folder, self.version = method, folder, 0
        self.learning = method not in ("cloud31b_direct", "frozen_base")
        self.ours = method.startswith("ours")
        self.live = folder.parent.name == "k8s"
        self.cfg = load_config()
        self.arch, self.spec = self.cfg["arch"], self.cfg["modes"][mode]
        self.lr_scale = 1.0
        if paper:
            self.spec = dict(self.spec, max_new_tokens=paper["wake_tokens"])
            self.cfg["teacher"]["max_tokens"] = paper["teacher_tokens"]
            self.cfg["paper_mec"] = True
            self.cfg["teacher_style"] = paper["teacher_style"]
            self.lr_scale = paper["lr_scale"]
            for key in ("lr_slow_lora", "lr_fast_lora", "lr_gnn"):
                self.arch[key] = float(self.arch[key]) * self.lr_scale
        self.rng = random.Random(seed + 515)
        self.anchors, self.last_policy = [], None
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.env = EdgeMECK8sEnv(mask_text_hop_roles=True)
        self.teacher = Teacher(dict(self.cfg, strict_mec_stream=True, schema_version="iotj_v1.7"),
                               mode, teacher_url=url)
        self.deployment = dict(model=method, cuda_visible=os.getenv("CUDA_VISIBLE_DEVICES"))
        if paper:
            self.deployment["paper_settings"] = paper
        if method == "cloud31b_direct":
            return
        if not torch.cuda.is_available():
            raise RuntimeError("GPU runs require CUDA")
        start = time.perf_counter()
        key = "qwen3_4b" if method == "ours_4b" else "qwen3_8b"
        path = resolve_model_path(key, cfg=self.cfg)
        self.wrapper = EdgeExpertLLMWrapper(path, device="cuda:0")
        torch.cuda.synchronize()
        self.deployment.update(device=torch.cuda.get_device_name(), load_s=time.perf_counter()-start,
                               path=path, torch=str(torch.__version__))
        if self.learning:
            self.mount(retention_prompts(folder.parent.parent, mode))
        torch.cuda.synchronize()
        self.deployment.update(self.resources(), ready_s=time.perf_counter()-start)

    def mount(self, prompts):
        w, a = self.wrapper, self.arch
        n = w.num_layers()
        self.start = max(2, round(n * (a["phys_start_ratio"] if self.ours else .40)))
        self.end = max(self.start + 2, min(n - 3, round(n * a["phys_end_ratio"]))) if self.ours else n-1
        self.projectors = compute_nullspace_projectors(
            w.model, w.tokenizer, prompts, list(range(self.start, n)),
            rank=a["nullspace_rank"], device=w.device)
        if self.ours:
            fast_start = max(self.end + 1, min(n-2, round(n * a["fast_start_ratio"])))
            self.fast = attach_persistent_fast_policy_loras(
                w.model, fast_start, self.projectors, rank=a["fast_lora_rank"], alpha=a["fast_lora_alpha"])
            w.graph_prefix = GraphToTokenPrefixEncoder(
                d_model=w.hidden_size(), d_g=a["d_g"], num_gnn_layers=a["num_gnn_layers"],
                num_heads=a["num_heads"], max_nodes=a["max_nodes"],
                target_embed_rms=w.measure_input_embed_rms(),
                use_physics_sensitivity=a["use_physics_sensitivity"]).to(
                    device=w.device, dtype=next(w.model.parameters()).dtype).eval()

    def resources(self):
        modules = [x for x in (self.wrapper.model, self.wrapper.graph_prefix) if x is not None]
        return dict(parameters=sum(p.numel() for m in modules for p in m.parameters()),
                    state_bytes=sum(t.numel()*t.element_size() for m in modules for t in m.state_dict().values()),
                    allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved(),
                    version=self.version)

    def wake(self, sc):
        if self.method == "cloud31b_direct":
            q = self.teacher
            tx, rx = q.tx, q.rx
            failed = False
            try:
                text = q._query_http_teacher([dict(role="system", content=IOT_EXPERT_SYSTEM_PROMPT),
                                              dict(role="user", content=sc.prompt_text)], temp=0.)
            except (requests.RequestException, KeyError, ValueError, IndexError):
                text, failed = "", True
            return extract_json_action(text), dict(http_tx=q.tx-tx, http_rx=q.rx-rx, rpc_error=failed, raw=text)
        torch.cuda.synchronize()
        out = self.wrapper.generate_wake_actions(
            [sc], batch_size=1, max_new_tokens=self.spec["max_new_tokens"],
            max_input_tokens=self.spec["max_input_tokens"], max_nodes=self.arch["max_nodes"])
        torch.cuda.synchronize()
        text = out["texts"][0]
        act = extract_json_action(text)
        if self.ours and not self.live and valid(act) and self.env.verify_action(sc, act).passed:
            self.anchors = (self.anchors + [(sc, strip_thinking(text))])[-24:]
        return act, dict(raw=text)

    def teach(self, cases):
        q = self.teacher
        tx, rx, calls = q.tx, q.rx, q.responses
        keyed = [replace(sc, scenario_id=hashlib.sha256(encode(sc.to_dict())).hexdigest()) for sc in cases]
        begin = time.perf_counter()
        records = q.generate_batch_chains(self.env, keyed, progress_every=0)
        if q.responses == calls:
            raise RuntimeError("No successful 31B response. Refusing to count a local fallback.")
        chains = []
        for sc, r in zip(cases, records):
            act = extract_json_action(r["action_json"])
            ok = r["passed"] and valid(act) and self.env.verify_action(sc, act).passed
            chains.append(r if ok else None)
        with (self.folder / "teacher.jsonl").open("ab") as log:
            for sc, record in zip(cases, records):
                log.write(encode(dict(tick=sc.scenario_id, record=record)) + b"\n")
        return chains, dict(http_tx=q.tx-tx, http_rx=q.rx-rx, teacher_s=time.perf_counter()-begin,
                            teacher_responses=q.responses-calls, rejected=chains.count(None))

    def sleep(self, ready, wave):
        # Measure a real checkpoint round trip on one successful update per normal trace/seed.
        measure = self.version == 0 and "_alibaba_" in self.folder.name and self.folder.name.endswith("_normal")
        return update(self, ready, wave, measure and not self.live)

    def train(self, ready, wave):
        cases, chains = map(list, zip(*ready))
        regime = self.env.build_regimes(20)[wave-1]
        with GPUEnergyProfiler() as power:
            if self.ours:
                self.anchors = consolidate_verified_chains(
                    self.wrapper, cases, chains, self.anchors,
                    is_rev_wave=regime["is_reversal"] and regime["req_tls"] != self.last_policy,
                    split_consolidation=True, fast_loras=self.fast, wave_num=wave,
                    arch_cfg=self.arch, max_in_tok=self.spec["max_input_tokens"],
                    max_nodes=self.arch["max_nodes"], phys_start=self.start, phys_end=self.end,
                    null_projectors=self.projectors, sleep_epochs=self.spec["sleep_epochs"],
                    eff_min_steps=self.arch["min_sleep_steps"], rng=self.rng)
            else:
                self.distill([(sc, ch["action_json"]) for sc, ch in ready])
            self.last_policy = regime["req_tls"]
        self.version += 1
        return dict(version=self.version, train_s=power.duration_sec, peak_gib=power.peak_vram_gb,
                    energy_wh=power.energy_wh if power.mean_power_w > 0 else None,
                    training_waves=[sc.wave for sc in cases])

    def distill(self, pairs):
        m = self.wrapper.model
        for p in m.parameters():
            p.requires_grad_(False)
        attached = attach_temp_nullspace_loras(m, self.start, self.end, self.projectors, rank=16, alpha=32.)
        try:
            params = [p for _, _, w in attached for p in (w.lora_A, w.lora_B)]
            opt = torch.optim.AdamW(params, lr=2.e-4 * getattr(self, "lr_scale", 1.0))
            replay = self.rng.sample(self.anchors, min(4, len(self.anchors)))
            sft_step_on_pairs(self.wrapper, pairs + replay, opt, self.rng, epochs=self.spec["sleep_epochs"],
                              batch_size=2, max_len=self.spec["max_input_tokens"])
            self.anchors = (self.anchors + pairs[:6])[-24:]
        finally:
            if hasattr(m, "disable_input_require_grads"):
                m.disable_input_require_grads()
            fold_and_unwrap_loras(attached, apply_nullspace=True)
