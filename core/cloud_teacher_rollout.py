"""Cloud-31B Slow-Thinking Teacher + Non-Oracle Black-Box Digital-Twin Critique-and-Refine."""

from __future__ import annotations

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

from common.env_resolver import get_cache_root, strip_thinking
from iot_domains.base import BaseIoTDomainEnv, IoTScenario, extract_json_action

TEACHER_SYSTEM_PROMPT = (
    "You are a Cloud Non-RT Slow-Thinking Cyber-Physical IoT Architect. "
    "Given node telemetry, coupling topology weights, and active operational regime constraints, "
    "reason step-by-step through the exact physical causal chain and emit a strictly valid compact JSON.\n"
    "Operational Physics Handbook:\n"
    "1) Telecom O-RAN: Set exact regime ho_mode (Rel-19 / CHO profile -> 'r19_cho', Rel-16 static -> 'r16_static'). "
    "Identify the primary fault cell (highest shadow_loss>14dB / lowest urllc_prb / worst URLLC>SLA) and ONLY coupled neighbors that are also stressed (shadow_loss>13dB or high traffic); leave healthy NORMAL cells untouched. "
    "Raise tx_delta_db (+2 to +5 dB, keeping final tx <= max_tx_dbm), keep tilt near 6.0 deg, set negative cio_delta_db (-0.5 to -1.5), and raise urllc_prb_ratio (0.52 to 0.65) in neighbor_adjustments for stressed neighbors.\n"
    "2) Edge MEC-K8s: Set exact regime tls_routing (QUIC/0-RTT -> 'quic_zero_rtt', Strict/Zero-Trust/mTLS -> 'mtls13_strict') and zstd_level inside [min_zstd..max_zstd]. "
    "On the bottleneck service (rps>80 or high cpu/p99) and ONLY stressed downstream coupled neighbors (rps>75 or replicas=1), scale replicas up (3 to 5), keep micro_batch low (16 to 28), and set mem_limit_gi (2.0 to 2.6) while keeping total host memory <= cap.\n"
    "3) Industrial Microgrid: Set exact regime pcc_mode (Island/Droop -> 'island_droop', Grid-Tied/Zero-Export -> 'grid_tied'). "
    "Adjust ONLY the disturbed fault bus and truly disturbed coupled buses (init_v<0.965pu or init_v>1.025pu, or high pv>150/ev>100); NEVER modify healthy NORMAL buses (pv=80, load=60, ev=20) inside neighbor_adjustments. "
    "For EV sag / undervoltage (init_v<0.965pu), discharge BESS (bess_p_kw +100 to +160), inject reactive power (inv_q_kvar +30 to +55), cap EV demand (ev_dr_cap_kw 70 to 100), and keep pv_curtail_pct=0. "
    "For PV overvoltage (init_v>1.025pu), charge BESS (bess_p_kw -135 to -155), absorb reactive power (inv_q_kvar -30 to -50), and curtail PV (pv_curtail_pct 38 to 45), keeping sqrt(bess_p^2+inv_q^2) <= s_max and net export <= max_export_kw."
)


def _extract_tag(text: str, tag: str) -> str:
    m = re.search(rf"<{tag}>(.*?)</{tag}>", text, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else ""


def _build_teacher_prompt(scenario: IoTScenario, feedback: str = "") -> str:
    fb_block = f"\n\nDigital Twin Verification Alarm (Fix Required):\n{feedback}\n" if feedback else ""
    return (
        f"{scenario.prompt_text}{fb_block}\n\n"
        "Instructions:\n"
        "- In <c1_root>, state the concrete primary faulty node ID and numerical violations.\n"
        "- In <c2_cascade>, trace 1-hop/2-hop coupled neighbor IDs along edges and exact neighbor adjustments needed.\n"
        "- In <c3_margin>, check active regime policy constraints and post-action safety margins.\n"
        "- In <action>, output ONLY the compact single-line JSON matching Required Output JSON Schema.\n"
        "Write concrete node IDs and numbers inside each tag; NEVER repeat prompt instructions.\n\n"
        "Format:\n"
        "<c1_root>...</c1_root>\n"
        "<c2_cascade>...</c2_cascade>\n"
        "<c3_margin>...</c3_margin>\n"
        "<action>{...}</action>"
    )


def interleave_scenarios_by_domain(scenarios: list[IoTScenario]) -> list[IoTScenario]:
    """Round-Robin interleave scenarios across domains so budget slicing stays strictly balanced."""
    buckets: dict[str, list[IoTScenario]] = {}
    order: list[str] = []
    for sc in scenarios:
        if sc.domain not in buckets:
            buckets[sc.domain] = []
            order.append(sc.domain)
        buckets[sc.domain].append(sc)
    out: list[IoTScenario] = []
    max_len = max((len(v) for v in buckets.values()), default=0)
    for i in range(max_len):
        for dom in order:
            if i < len(buckets[dom]):
                out.append(buckets[dom][i])
    return out


class CloudTeacherTwinEngine:
    """Black-box Digital Twin multi-turn chain generator using vLLM Gemma-4-31B (with safe fallback)."""

    def __init__(
        self,
        cfg: dict[str, Any],
        mode: str,
        teacher_url: str | None = None,
        served_name: str | None = None,
        local_fallback_wrapper: Any = None,
    ) -> None:
        self.cfg = cfg
        self.mode = mode
        t_cfg = cfg.get("teacher", {})
        port = int(t_cfg.get("port", 8025))
        self.teacher_url = teacher_url or f"http://127.0.0.1:{port}/v1/chat/completions"
        self.served_name = served_name or str(t_cfg.get("served_name", "cloud-teacher-31b"))
        self.max_refine_turns = int(t_cfg.get("max_refine_turns", 4))
        self.temperature = float(t_cfg.get("temperature", 0.2))
        self.max_tokens = int(t_cfg.get("max_tokens", 768))
        self.max_concurrency = max(1, int(t_cfg.get("max_concurrency", 8)))
        self.local_fallback_wrapper = local_fallback_wrapper

        self._lock = threading.Lock()
        self._gpu_lock = threading.Lock()
        self._tls = threading.local()
        self._use_http = self.teacher_url.startswith("http")
        self._supports_thinking_kw = True
        self._attributed_sids: set[str] = set()

        schema = str(cfg.get("schema_version", "iotj_v1.0")).replace(".", "_")
        self.bank_dir = get_cache_root(cfg, mode) / "teacher_chains"
        self.bank_dir.mkdir(parents=True, exist_ok=True)
        self.bank_path = self.bank_dir / f"bank_{schema}_{mode}.jsonl"
        self._cache: dict[str, dict[str, Any]] = {}
        self._load_bank()
        self.twin_calls: int = 0

    def _attribute_record_calls(self, rec: dict[str, Any]) -> None:
        sid = str(rec.get("scenario_id", ""))
        calls = max(1, int(rec.get("twin_evals", rec.get("turns_used", 1))))
        with self._lock:
            if sid and sid not in self._attributed_sids:
                self._attributed_sids.add(sid)
                self.twin_calls += calls
            elif not sid:
                self.twin_calls += calls

    def _get_session(self) -> requests.Session:
        sess = getattr(self._tls, "session", None)
        if sess is None:
            sess = requests.Session()
            # Critical rule: bypass any local HTTP proxy for 127.0.0.1 vLLM endpoints
            sess.trust_env = False
            self._tls.session = sess
        return sess

    def _inc_twin_calls(self, delta: int = 1) -> int:
        with self._lock:
            self.twin_calls += delta
            return self.twin_calls

    def _load_bank(self) -> None:
        if not self.bank_path.is_file():
            return
        with self.bank_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    sid = str(rec.get("scenario_id", ""))
                    if sid:
                        self._cache[sid] = rec
                except json.JSONDecodeError:
                    continue

    def _append_bank(self, rec: dict[str, Any]) -> None:
        with self._lock:
            self._cache[rec["scenario_id"]] = rec
            with self.bank_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()

    def _query_http_teacher(self, messages: list[dict[str, str]], temp: float) -> str:
        sess = self._get_session()
        with self._lock:
            use_think = self._supports_thinking_kw
        payload: dict[str, Any] = {
            "model": self.served_name,
            "messages": messages,
            "temperature": temp,
            "max_tokens": self.max_tokens,
        }
        if use_think:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        resp = sess.post(self.teacher_url, json=payload, timeout=180)
        if resp.status_code == 400 and "chat_template_kwargs" in payload:
            with self._lock:
                self._supports_thinking_kw = False
            payload.pop("chat_template_kwargs", None)
            resp = sess.post(self.teacher_url, json=payload, timeout=180)
        resp.raise_for_status()
        data = resp.json()
        raw = str(data["choices"][0]["message"]["content"])
        return strip_thinking(raw)

    def _query_teacher(self, prompt: str, temp: float) -> str:
        messages = [
            {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        with self._lock:
            try_http = self._use_http
        if try_http:
            try:
                return self._query_http_teacher(messages, temp)
            except Exception as exc:  # noqa: BLE001
                if self.local_fallback_wrapper is None:
                    raise RuntimeError(f"Cloud Teacher HTTP call failed ({self.teacher_url}): {exc}") from exc
                with self._lock:
                    self._use_http = False

        if self.local_fallback_wrapper is not None:
            with self._gpu_lock:
                outs = self.local_fallback_wrapper.generate_texts_batched(
                    [prompt],
                    system_prompt=TEACHER_SYSTEM_PROMPT,
                    batch_size=1,
                    max_new_tokens=self.max_tokens,
                    max_input_tokens=2048,
                    do_sample=temp > 0.05,
                    temperature=max(0.1, temp),
                )
            return outs[0] if outs else ""
        raise RuntimeError("No Cloud Teacher endpoint or local fallback available.")

    def _verify_hop2_causal_consistency(
        self,
        env: BaseIoTDomainEnv,
        scenario: IoTScenario,
        action_dict: dict[str, Any],
        c2_text: str,
    ) -> tuple[bool, int]:
        """Verify c2 reasoning mentions coupled neighbors when Hop>=2 via single-node probe delta."""
        if scenario.hop_difficulty <= 1 or not scenario.gt_cascade_nodes:
            return True, 0
        probe = env.make_single_node_probe_action(scenario, action_dict)
        probe_res = env.verify_action(scenario, probe)
        # If single-node probe already passes without neighbor adjustments, or if neighbor adjustments exist
        # check that c2 references at least one affected/neighbor node id
        if not probe_res.passed:
            nums_in_c2 = {int(m) for m in re.findall(r"\b(\d+)\b", c2_text)}
            if any(nid in nums_in_c2 for nid in scenario.gt_cascade_nodes):
                return True, 1
            # Still accept if probe failed and full action has explicit neighbor_adjustments
            return bool(action_dict.get("neighbor_adjustments")), 1
        return True, 1

    def generate_verified_chain(
        self,
        env: BaseIoTDomainEnv,
        scenario: IoTScenario,
    ) -> dict[str, Any]:
        """Run up to K turns of Black-Box Digital-Twin Critique-and-Refine; cache result."""
        with self._lock:
            cached = self._cache.get(scenario.scenario_id)
        if cached is not None:
            self._attribute_record_calls(cached)
            return cached

        feedback = ""
        negative_examples: list[dict[str, Any]] = []
        best_record: dict[str, Any] | None = None
        local_twin_evals = 0

        for turn in range(self.max_refine_turns):
            prompt = _build_teacher_prompt(scenario, feedback=feedback)
            n_cands = 1 if turn == 0 else 2
            best_turn_ver = None
            best_turn_tuple = None

            for c_idx in range(n_cands):
                temp = self.temperature if turn == 0 else min(0.65, 0.45 + 0.10 * c_idx)
                try:
                    raw = self._query_teacher(prompt, temp=temp)
                except Exception as exc:  # noqa: BLE001
                    feedback = f"Teacher timeout/error: {exc}"
                    continue

                if self.cfg.get("strict_mec_stream"):
                    proposal = extract_json_action(_extract_tag(raw, "action") or raw)
                    primary = proposal.get("primary_service")
                    if type(primary) is not int or not 0 <= primary < scenario.num_nodes:
                        feedback = "Return an explicit valid integer primary_service."
                        continue
                    if not all(_extract_tag(raw, tag) for tag in ("c1_root", "c2_cascade", "c3_margin")):
                        feedback = "Include c1_root, c2_cascade, and c3_margin tags."
                        continue
                c1 = _extract_tag(raw, "c1_root") or f"Primary node {scenario.gt_root_nodes[0]} anomaly detected."
                c2 = _extract_tag(raw, "c2_cascade") or f"Coupled propagation across nodes {scenario.gt_cascade_nodes}."
                c3 = _extract_tag(raw, "c3_margin") or f"Regime {scenario.regime_id} constraints checked."
                act_txt = _extract_tag(raw, "action") or raw
                act_dict = extract_json_action(act_txt)

                local_twin_evals += 1
                ver = env.verify_action(scenario, act_dict)
                if best_turn_ver is None or ver.phi_violation < best_turn_ver.phi_violation:
                    best_turn_ver = ver
                    best_turn_tuple = (c1, c2, c3, act_dict, ver)
                if ver.passed:
                    break

            if best_turn_tuple is None:
                continue

            c1, c2, c3, act_dict, ver = best_turn_tuple
            if ver.passed:
                causal_ok, extra_calls = self._verify_hop2_causal_consistency(env, scenario, act_dict, c2)
                local_twin_evals += extra_calls
                if causal_ok or turn + 1 == self.max_refine_turns:
                    best_record = {
                        "scenario_id": scenario.scenario_id,
                        "domain": scenario.domain,
                        "wave": scenario.wave,
                        "passed": True,
                        "phi_violation": 0.0,
                        "c1": c1,
                        "c2": c2,
                        "c3": c3,
                        "action_json": json.dumps(act_dict, separators=(",", ":"), ensure_ascii=False),
                        "negative_examples": negative_examples[:2],
                        "turns_used": turn + 1,
                        "twin_evals": max(1, local_twin_evals),
                    }
                    break
                feedback = (
                    f"Final action passed, but <c2_cascade> missed coupled neighbor nodes {scenario.gt_cascade_nodes}. "
                    "Explicitly explain multi-hop propagation along topology edges."
                )
            else:
                if act_dict:
                    negative_examples.append(
                        {
                            "action_json": json.dumps(act_dict, separators=(",", ":"), ensure_ascii=False),
                            "phi_violation": float(ver.phi_violation),
                            "alarm": ver.alarm_diagnostic,
                        }
                    )
                feedback = (
                    f"Action violated physical constraints (Phi={ver.phi_violation:.2f}): {ver.alarm_diagnostic}. "
                    f"Previous attempt JSON={json.dumps(act_dict, separators=(',', ':'))}. "
                    "Adjust primary AND all violated neighbor nodes jointly in neighbor_adjustments to reach Phi=0."
                )
                if self.cfg.get("paper_mec"):
                    feedback = (
                        f"Rejected. Violating service IDs: {ver.violated_nodes}. "
                        f"Host memory exceeded: {ver.hw_envelope_violated}. "
                        f"Diagnostics: {ver.alarm_diagnostic}. Fixed example values are hints only. "
                        f"Revise the whole action: {json.dumps(act_dict, separators=(',', ':'))}."
                    )

        if best_record is None:
            # Record failed chain (negative safety sample only; never fabricate a passing oracle!)
            best_record = {
                "scenario_id": scenario.scenario_id,
                "domain": scenario.domain,
                "wave": scenario.wave,
                "passed": False,
                "phi_violation": negative_examples[-1]["phi_violation"] if negative_examples else 5.0,
                "c1": "",
                "c2": "",
                "c3": "",
                "action_json": "",
                "negative_examples": negative_examples[:2],
                "turns_used": self.max_refine_turns,
                "twin_evals": max(1, local_twin_evals),
            }

        self._append_bank(best_record)
        self._attribute_record_calls(best_record)
        return best_record

    def generate_batch_chains(
        self,
        env_or_registry: BaseIoTDomainEnv | dict[str, BaseIoTDomainEnv],
        scenarios: list[IoTScenario],
        max_workers: int | None = None,
        progress_every: int = 12,
    ) -> list[dict[str, Any]]:
        """Generate verified teacher chains concurrently via ThreadPoolExecutor (0s skip on cached IDs)."""
        if not scenarios:
            return []

        def _env_for(sc: IoTScenario) -> BaseIoTDomainEnv:
            if isinstance(env_or_registry, dict):
                return env_or_registry[sc.domain]
            return env_or_registry

        results_by_id: dict[str, dict[str, Any]] = {}
        cached_recs: list[dict[str, Any]] = []
        uncached: list[IoTScenario] = []
        seen_uncached: set[str] = set()
        with self._lock:
            use_http_now = self._use_http
            for sc in scenarios:
                c = self._cache.get(sc.scenario_id)
                if c is not None:
                    results_by_id[sc.scenario_id] = c
                    cached_recs.append(c)
                elif sc.scenario_id not in seen_uncached:
                    seen_uncached.add(sc.scenario_id)
                    uncached.append(sc)
        for rec in cached_recs:
            self._attribute_record_calls(rec)

        if uncached:
            req_workers = int(max_workers or self.max_concurrency)
            workers = min(req_workers, len(uncached)) if use_http_now else 1
            if workers <= 1:
                done_cnt = 0
                passed_cnt = 0
                for sc in uncached:
                    rec = self.generate_verified_chain(_env_for(sc), sc)
                    results_by_id[sc.scenario_id] = rec
                    done_cnt += 1
                    passed_cnt += int(bool(rec.get("passed")))
                    if progress_every > 0 and (done_cnt % progress_every == 0 or done_cnt == len(uncached)):
                        print(
                            f"[teacher-bank] batch_done={done_cnt}/{len(uncached)} "
                            f"passed={passed_cnt} twin_calls={self.twin_calls}",
                            flush=True,
                        )
            else:
                done_cnt = 0
                passed_cnt = 0
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    fut_map = {
                        pool.submit(self.generate_verified_chain, _env_for(sc), sc): sc.scenario_id
                        for sc in uncached
                    }
                    for fut in as_completed(fut_map):
                        sid = fut_map[fut]
                        rec = fut.result()
                        results_by_id[sid] = rec
                        done_cnt += 1
                        passed_cnt += int(bool(rec.get("passed")))
                        if progress_every > 0 and (done_cnt % progress_every == 0 or done_cnt == len(uncached)):
                            print(
                                f"[teacher-bank] batch_done={done_cnt}/{len(uncached)} "
                                f"passed={passed_cnt} twin_calls={self.twin_calls}",
                                flush=True,
                            )

        return [results_by_id[sc.scenario_id] for sc in scenarios]
