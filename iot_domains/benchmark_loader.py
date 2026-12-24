"""Unified benchmark preparation and Hard Validation Gate loader."""

from __future__ import annotations

import csv
import json
import os
import random
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

from common.env_resolver import get_datasets_dir, get_project_root, load_config
from iot_domains.base import BaseIoTDomainEnv
from iot_domains.edge_mec_k8s import EdgeMECK8sEnv
from iot_domains.industrial_microgrid import IndustrialMicrogridEnv
from iot_domains.telecom_oran import TelecomORANEnv

csv.field_size_limit(10_000_000)


def build_domain_registry(cfg: dict[str, Any] | None = None) -> dict[str, BaseIoTDomainEnv]:
    cfg_obj = cfg if cfg is not None else load_config()
    arch = cfg_obj.get("arch", {})
    mask_roles = bool(arch.get("mask_text_hop_roles", False))
    subtle_rev = bool(arch.get("subtle_reversal_prompt", False))
    return {
        "telecom_oran": TelecomORANEnv(mask_text_hop_roles=mask_roles, subtle_reversal_prompt=subtle_rev),
        "edge_mec_k8s": EdgeMECK8sEnv(mask_text_hop_roles=mask_roles, subtle_reversal_prompt=subtle_rev),
        "industrial_microgrid": IndustrialMicrogridEnv(mask_text_hop_roles=mask_roles, subtle_reversal_prompt=subtle_rev),
    }


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_dataset_retry(path: str, retries: int = 3, **kwargs: Any) -> Any:
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
    from datasets import load_dataset

    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            return load_dataset(path, **kwargs)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(3.0 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _pick_split(ds_obj: Any, preferred: tuple[str, ...]) -> Any:
    if hasattr(ds_obj, "keys"):
        keys = list(ds_obj.keys())
        for name in preferred:
            if name in keys:
                return ds_obj[name]
        return ds_obj[keys[0]]
    return ds_obj


def _parse_oranbench_rows(rows: list[Any], n_samples: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed + 202)
    rng.shuffle(rows)
    norm_rows: list[tuple[str, list[str], Any]] = []
    for row in rows:
        if isinstance(row, dict):
            q = str(row.get("question", "")).strip()
            raw_choices = row.get("choices") or row.get("options") or []
            ans = row.get("answer", 0)
        elif isinstance(row, (list, tuple)) and len(row) >= 3:
            q = str(row[0]).strip()
            raw_choices = row[1] if isinstance(row[1], (list, tuple)) else []
            ans = row[2]
        else:
            continue
        norm_rows.append((q, [str(c) for c in raw_choices], ans))

    int_vals = [
        int(a) for _, _, a in norm_rows[:200]
        if isinstance(a, int) or (isinstance(a, str) and a.strip().isdigit())
    ]
    one_based = bool(int_vals) and min(int_vals) >= 1 and max(int_vals) == 4 and 0 not in int_vals

    out: list[dict[str, Any]] = []
    for q, raw_choices, ans in norm_rows:
        clean_choices = [re.sub(r"^\s*(?:[1-9]|[A-Ja-j])[.)]\s*", "", str(c)).strip() for c in raw_choices]
        if isinstance(ans, str):
            s = ans.strip()
            ans_idx = (
                (int(s) - (1 if one_based or int(s) >= len(clean_choices) else 0))
                if s.isdigit()
                else (ord(s.upper()[0]) - ord("A") if s else 0)
            )
        else:
            ans_idx = int(ans) - (1 if one_based else 0)
        if q and len(clean_choices) >= 2 and 0 <= ans_idx < len(clean_choices):
            out.append({"id": f"oran_{len(out):04d}", "question": q, "choices": clean_choices, "answer_idx": ans_idx})
            if len(out) >= n_samples:
                break
    return out


def _fetch_oranbench_github(n_samples: int, seed: int) -> list[dict[str, Any]]:
    urls = [
        "https://raw.githubusercontent.com/prnshv/ORAN-Bench-13K/main/Benchmark/Fin_M.json",
        "https://raw.githubusercontent.com/prnshv/ORAN-Bench-13K/main/Benchmark/Fin_E.json",
        "https://raw.githubusercontent.com/prnshv/ORAN-Bench-13K/main/Benchmark/Fin_D.json",
        "https://raw.githubusercontent.com/prnshv/ORAN-Bench-13K/main/MCQA/Fin_M.json",
        "https://raw.githubusercontent.com/prnshv/ORAN-Bench-13K/main/MCQA/Fin_E.json",
    ]
    rows: list[Any] = []
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                txt = resp.read().decode("utf-8", errors="replace").strip()
            if not txt:
                continue
            try:
                parsed = json.loads(txt)
                if isinstance(parsed, list):
                    rows.extend(parsed)
                elif isinstance(parsed, dict) and isinstance(parsed.get("data"), list):
                    rows.extend(parsed["data"])
            except json.JSONDecodeError:
                for line in txt.splitlines():
                    line = line.strip()
                    if line:
                        try:
                            rows.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
            if len(rows) >= max(100, n_samples * 2):
                break
        except Exception:  # noqa: BLE001
            continue
    return _parse_oranbench_rows(rows, n_samples, seed)


def _prepare_oranbench(n_samples: int, seed: int, allow_smoke_synth: bool) -> tuple[list[dict[str, Any]], str]:
    last_exc: Exception | None = None
    try:
        ds_obj = _load_dataset_retry("prnshv/ORANBench", retries=2)
        ds = _pick_split(ds_obj, ("test", "train", "validation"))
        out = _parse_oranbench_rows(list(ds), n_samples, seed)
        if len(out) >= min(12, n_samples):
            return out, "prnshv/ORANBench"
        raise RuntimeError(f"Insufficient ORANBench rows: {len(out)}")
    except Exception as exc:  # noqa: BLE001
        last_exc = exc

    try:
        out_gh = _fetch_oranbench_github(n_samples, seed)
        if len(out_gh) >= min(12, n_samples):
            return out_gh, "prnshv/ORAN-Bench-13K (GitHub raw)"
    except Exception as exc:  # noqa: BLE001
        last_exc = exc

    if not allow_smoke_synth:
        raise RuntimeError(f"Hard Validation Gate: ORANBench load failed ({last_exc}).")

    fb = [
        ("Which O-RAN interface connects Near-RT RIC to E2 Nodes?", ["E2 interface", "O1 interface", "A1 interface", "Xn interface"], 0),
        ("Which O-RAN controller hosts rApps with >1s control loops?", ["Non-RT RIC", "Near-RT RIC", "O-RU", "UPF"], 0),
    ]
    return [{"id": f"oran_s_{i}", "question": fb[i % 2][0], "choices": fb[i % 2][1], "answer_idx": fb[i % 2][2]} for i in range(n_samples)], "ORANBench-OfflineSmoke"


DEFAULT_DISJOINT_ANCHOR_PROMPTS: list[str] = [
    "Explain the physical difference between series and parallel RLC resonance circuits.",
    "Derive the closed-form solution for a first-order linear ordinary differential equation with constant coefficients.",
    "Compare TCP congestion control algorithms Reno and CUBIC under high bandwidth-delay product links.",
    "State Bayes' theorem and illustrate how prior distributions affect posterior inference on small samples.",
    "Summarize the trade-off between bias and variance in regularized linear regression models.",
    "Describe how Shannon's channel capacity scales with bandwidth and signal-to-noise ratio in an AWGN channel.",
    "Explain why eigenvalue decomposition applies to symmetric real matrices and guarantees orthogonal eigenvectors.",
    "Contrast synchronous and asynchronous consensus protocols in fault-tolerant distributed systems.",
    "Outline the thermodynamic efficiency limit of an ideal Carnot heat engine operating between two reservoirs.",
    "Explain the role of virtual memory page tables and translation lookaside buffers in modern operating systems.",
    "Describe how Huffman coding achieves optimal prefix-free lossless compression for known symbol probabilities.",
    "Compare breadth-first search and Dijkstra's algorithm for shortest paths on weighted directed graphs.",
    "Explain how negative feedback stabilizes gain and expands bandwidth in operational amplifier circuits.",
    "Summarize the central limit theorem and the conditions under which sample means converge to a normal distribution.",
    "Describe how orthogonal frequency-division multiplexing mitigates multipath fading using a cyclic prefix.",
    "Explain the difference between convex and non-convex optimization with respect to local and global minima.",
    "Outline the main causes of deadlock in concurrent programming and standard prevention strategies.",
    "Describe how lithium-ion battery state-of-charge estimation combines coulomb counting with Kalman filtering.",
    "Explain the Nyquist-Shannon sampling theorem and how aliasing arises when sampling below twice the bandwidth.",
    "Compare strong and weak duality in linear programming and state complementary slackness conditions.",
]


def _prepare_mmlu_pro(
    n_samples: int, seed: int, allow_smoke_synth: bool, n_anchors: int = 20
) -> tuple[list[dict[str, Any]], list[str], str]:
    try:
        ds_obj = _load_dataset_retry("TIGER-Lab/MMLU-Pro")
        ds = _pick_split(ds_obj, ("test", "validation", "train"))
        rows = list(ds)
        rng = random.Random(seed + 303)
        rng.shuffle(rows)
        out: list[dict[str, Any]] = []
        eval_questions: set[str] = set()
        for row in rows:
            q = str(row.get("question", "")).strip()
            choices = row.get("options") or []
            ans_idx = int(row.get("answer_index", 0))
            if q and len(choices) >= 2 and 0 <= ans_idx < len(choices):
                out.append({"id": f"mmlu_{len(out):04d}", "question": q, "choices": [str(c) for c in choices], "answer_idx": ans_idx})
                eval_questions.add(q)
                if len(out) >= n_samples:
                    break
        anchors: list[str] = []
        for row in rows[len(out) :]:
            q = str(row.get("question", "")).strip()
            if q and q not in eval_questions:
                anchors.append(q)
                if len(anchors) >= n_anchors:
                    break
        if len(anchors) < n_anchors:
            anchors.extend(DEFAULT_DISJOINT_ANCHOR_PROMPTS[: n_anchors - len(anchors)])
        if len(out) >= min(12, n_samples):
            return out, anchors, "TIGER-Lab/MMLU-Pro"
        raise RuntimeError(f"Insufficient MMLU-Pro rows: {len(out)}")
    except Exception as exc:
        if not allow_smoke_synth:
            raise RuntimeError(f"Hard Validation Gate: MMLU-Pro load failed ({exc}).") from exc

    fb = [
        ("In an M/M/1 queue with mu=100 and lambda=60, what is mean sojourn time 1/(mu-lambda)?", ["10 ms", "25 ms", "40 ms", "60 ms"], 1),
        ("In a radial feeder with voltage V0=1.0 pu, which quantity most directly affects voltage magnitude?", ["Reactive power Q and X/R coupling", "Clock frequency", "Packet TTL", "ASCII encoding"], 0),
    ]
    return (
        [{"id": f"mmlu_s_{i}", "question": fb[i % 2][0], "choices": fb[i % 2][1], "answer_idx": fb[i % 2][2]} for i in range(n_samples)],
        list(DEFAULT_DISJOINT_ANCHOR_PROMPTS[:n_anchors]),
        "MMLU-Pro-OfflineSmoke",
    )


def _prepare_ifeval(n_samples: int, seed: int, allow_smoke_synth: bool) -> tuple[list[dict[str, Any]], str]:
    try:
        ds_obj = _load_dataset_retry("google/IFEval")
        ds = _pick_split(ds_obj, ("train", "test", "validation"))
        rows = list(ds)
        rng = random.Random(seed + 404)
        rng.shuffle(rows)
        out: list[dict[str, Any]] = []
        for row in rows[:n_samples]:
            p = str(row.get("prompt", "")).strip()
            inst_ids = list(row.get("instruction_id_list") or [])
            kwargs = list(row.get("kwargs") or [])
            if p and inst_ids:
                out.append({"id": f"ifeval_{row.get('key', len(out))}", "prompt": p, "instruction_id_list": inst_ids, "kwargs": kwargs})
        if len(out) >= min(12, n_samples):
            return out, "google/IFEval"
        raise RuntimeError(f"Insufficient IFEval rows: {len(out)}")
    except Exception as exc:
        if not allow_smoke_synth:
            raise RuntimeError(f"Hard Validation Gate: google/IFEval load failed ({exc}).") from exc

    fb = [
        {"id": "ifeval_s_0", "prompt": "Explain why cache size affects memory usage in two short sentences without any commas.", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
        {"id": "ifeval_s_1", "prompt": "Summarize batch logging in three bullet points using * and include <<Batch Logging>> as title.", "instruction_id_list": ["detectable_format:title", "detectable_format:number_bullet_lists"], "kwargs": [{}, {"num_bullets": 3}]},
    ]
    return [fb[i % 2] for i in range(n_samples)], "IFEval-OfflineSmoke"


def _build_iot_rca_audit(n_samples: int, seed: int) -> list[dict[str, Any]]:
    """Multi-domain cyber-physical multi-hop root-cause triage MCQA across O-RAN, MEC-K8s, and Microgrid."""
    rng = random.Random(seed + 777)
    templates = [
        (
            "In an 8-cell O-RAN cluster (edges 0-1:0.85, 1-2:0.88, 1-5:0.82), Cell-0 had shadow_loss=16.6 dB and raised tx from 25.0 to 28.0 dBm with cio=-1.0 dB. Immediately, Cell-1 SINR fell from 12.1 to 6.9 dB and Cell-5 URLLC delay rose to 9.2 ms. What is the exact causal chain?",
            [
                "Cell-0 power boost raised co-channel interference into Cell-1 while negative CIO shifted handover load across 0->1->5, saturating Cell-5 PRBs",
                "Cell-5 antenna downtilt exceeded 10 deg, reflecting interference back onto Cell-0 and triggering an R16 timer expiry on Cell-1",
                "Cell-1 PRB ratio dropped to 0.15 due to backhaul packet loss, causing Cell-0 blockage to spike from 9.5 to 16.6 dB",
                "Cell-2 autonomously switched to r19_cho while Cell-0 remained on r16_static, creating a dual-connectivity loop on Cell-5",
            ],
            0,
        ),
        (
            "In O-RAN Carbon-Cap R19 mode (max_tx=29.5 dBm, ho_mode=r19_cho, URLLC<=6.8 ms), Cell-4 suffers shadow_loss=16.2 dB and Cell-5 has load=0.56. An edge policy sets Cell-4 tx=29.0 dBm, ho_mode=r19_cho, prb=0.60, leaving Cell-5 untouched (tx=26.0, prb=0.26). Why does the cluster still fail SLA?",
            [
                "Cell-4 is locally stabilized, but Cell-5 remains under-provisioned in PRB (0.26) and absorbs extra interference/handover load from Cell-4 across the 0.86 edge",
                "Cell-4 tx=29.0 dBm exceeds the Carbon-Cap 29.5 dBm ceiling due to r19_cho +0.8 dB gain",
                "ho_mode=r19_cho doubles M/M/1 queueing delay unless tilt_deg is reduced below 2.0 deg on all 8 cells",
                "Cell-4 prb=0.60 starves eMBB traffic on Cell-0 and violates Cell-0 min_tx=18.5 dBm",
            ],
            0,
        ),
        (
            "During O-RAN Emergency Public-Safety reversal (Wave 9), Cell-3 keeps ho_mode=r16_static with tx=33.0 dBm (max_tx=37.5 dBm) and achieves local SINR=9.1 dB, URLLC=4.9 ms. Why does the Near-RT RIC reject this action?",
            [
                "Emergency Public-Safety mandates r19_cho conditional handover and forbids r16_static, flagging a stale regime policy violation despite adequate local SINR",
                "Emergency mode caps tx_power at 29.5 dBm, so 33.0 dBm causes immediate co-channel saturation on Cell-7",
                "r16_static automatically clamps urllc_prb_ratio to 0.15 whenever blockage_db exceeds 15.0 dB",
                "Cell-3 cannot pair with Cell-7 under r16_static unless cio_delta_db is strictly positive (+4.0 dB)",
            ],
            0,
        ),
        (
            "In O-RAN N-1 backhaul/link rewiring, primary link (1,2) fails and backup tie-link (1,7)=0.76 activates. Cell-1 experiences shadow_loss=16.6 dB. Which neighbor MUST be jointly coordinated alongside Cell-1 when Cell-7 is near capacity?",
            [
                "Cell-7 (the newly activated 0.76 coupled neighbor) and its 2-hop downstream Cell-6, rather than the severed Cell-2",
                "Cell-2 exclusively, because static geographic coordinates keep Cell-1 and Cell-2 coupled regardless of topology matrix A_t",
                "Only Cell-1 requires adjustment because N-1 link failure isolates Cell-1 from all interference",
                "Cell-0 and Cell-3 only, because diagonal adjacency weights equal zero",
            ],
            0,
        ),
        (
            "In Edge MEC-K8s (Host-0: svc 0,1,2,4; Host-1: svc 3,5,6,7; host_mem_cap=21.5 GiB), stream-preproc (svc 2) scales from 1 to 6 replicas with mem_limit_gi=4.0 GiB and micro_batch=64. What cascading failure occurs?",
            [
                "svc 2 consumes 10.8 GiB on Host-0 pushing Host-0 past 21.5 GiB AND amplifies downstream arrival spillover across 2->3->4, overloading npu-infer (svc 3)",
                "svc 2 scaling reduces Host-1 RAM usage below minimum threshold, causing OOMKill on alert-router (svc 5)",
                "High micro_batch=64 reduces req_mem_gi on svc 2 while raising zstd_level above 9 on timeseries-db",
                "Scaling svc 2 to 6 replicas triggers TLS 1.3 cipher renegotiation failure on ingress-gw (svc 0)",
            ],
            0,
        ),
        (
            "In Edge MEC-K8s Thermal-Throttle mode (req_tls=quic_zero_rtt, zstd<=4, P99<=34.0 ms), zstd-spool (svc 4) runs replicas=3, mem=2.2 Gi, micro_batch=24, zstd=6, yielding CPU=48% and Host-0 mem=14.2 Gi. Why does svc 4 violate SLA?",
            [
                "zstd_level=6 violates the thermal policy cap zstd<=4 and adds compression latency pushing P99 past the 34.0 ms limit",
                "replicas=3 on Host-0 exceeds the 2-replica maximum per edge microservice in QUIC mode",
                "Host-0 mem=14.2 Gi exceeds the 12.0 Gi thermal envelope even though cap is 22.5 Gi",
                "quic_zero_rtt disables micro-batching below batch=64, starving CPU below 50%",
            ],
            0,
        ),
        (
            "In Edge MEC-K8s Compact Zero-Trust mode (Wave 17, req_tls=mtls13_strict, zstd in [4..7], host_mem<=21.5 Gi), bottleneck svc 1 has rps=125 and neighbor svc 2 has rps=96. Why does setting replicas=8, mem=3.5 Gi on both svc 1 and svc 2 fail?",
            [
                "Host-0 memory becomes 0.45*(8*3.5 + 8*3.5 + normal) > 21.5 Gi, violating the edge node memory budget despite low P99 latency",
                "replicas=8 forces CPU utilization above 95% under Little's Law queueing",
                "mem_limit_gi=3.5 Gi is below the minimum 4.0 Gi requirement for mtls13_strict",
                "zstd_level=5 cannot run with micro_batch=24 when replicas exceed 4",
            ],
            0,
        ),
        (
            "When Edge MEC-K8s fails over from link (2,3) to backup edge route (2,6)=0.80, stream-preproc (svc 2) bursts to 125 RPS. Which downstream node suddenly inherits arrival spillover and memory pressure?",
            [
                "timeseries-db (svc 6) on Host-1 via the newly active 0.80 edge, rather than npu-infer (svc 3)",
                "auth-cache (svc 1) solely, because Host-0 services always absorb downstream bursts",
                "npu-infer (svc 3) receives double spillover even though link (2,3) weight dropped to 0.0",
                "No downstream node is affected because backup routes carry zero backpressure",
            ],
            0,
        ),
        (
            "In the 9-Bus Industrial Microgrid (island_droop mode, droop_gain=0.0022, |df|<=0.20 Hz, max_imbalance<=40 kW), Bus-3 EV hub surges to 235 kW (net -285 kW) and coupled Bus-5 Fab has net -125 kW. What happens if only Bus-3 discharges BESS +240 kW?",
            [
                "Bus-5 remains at -125 kW deficit, leaving system-wide net imbalance at -170 kW (|df|=0.374 Hz > 0.20 Hz) and dragging Bus-5 voltage below 0.945 p.u.",
                "Bus-3 BESS +240 kW immediately restores Bus-5 voltage to 1.000 p.u. but causes Bus-0 substation transformer saturation",
                "Droop frequency deviation drops to 0.000 Hz in islanded mode whenever Bus-3 is compensated",
                "Apparent power S=240 kVA on Bus-3 violates the 260 kVA inverter rating",
            ],
            0,
        ),
        (
            "During Noon Overvoltage Control (grid_tied, V in [0.955, 1.040] p.u., export<=220 kW), Bus-2 PV surges to 340 kW. An operator sets Bus-2 bess_p_kw=-250 kW and inv_q_kvar=-120 kVar (pv_curtail_pct=0). Why is this action rejected?",
            [
                "Inverter apparent power S = sqrt((-250)^2 + (-120)^2) = 277.3 kVA exceeds the s_max_kva=260 kVA rating",
                "Negative bess_p_kw discharges the battery and pushes Bus-2 voltage above 1.08 p.u.",
                "grid_tied mode forbids reactive power absorption (inv_q_kvar < 0) on PV feeders",
                "Total net imbalance becomes -250 kW, causing island frequency collapse below 49.5 Hz",
            ],
            0,
        ),
        (
            "During Wave 17 Zero-Export Reconnect reversal (req_pcc=grid_tied, export<=50 kW, |df|<=0.12 Hz), Bus-8 rooftop PV outputs 310 kW and Bus-6 generates 285 kW surplus. Keeping pcc_mode='island_droop' with bess_p=-150 kW on Bus-8 still fails. Why?",
            [
                "First, island_droop is a stale policy violating req_pcc='grid_tied'; second, Bus-6 surplus still leaves net export > 50 kW without joint Bus-6 BESS/curtailment",
                "grid_tied mode allows unlimited export up to 500 kW so only inv_q_kvar needs adjustment",
                "pv_curtail_pct=40% on Bus-8 reduces reactive power by 40% and drops Bus-0 voltage below 0.90 p.u.",
                "Droop gain in grid_tied mode is 10x larger than in island_droop mode",
            ],
            0,
        ),
        (
            "After an N-1 line outage opens tie (3,5) and closes normally-open switch (3,8)=0.82 in the 9-bus microgrid, Bus-3 experiences a 240 kW EV charging spike. Which bus experiences immediate DistFlow voltage coupling?",
            [
                "Bus-8 (pv-bess-3) across the closed 0.82 tie switch, alongside Bus-2 across (2,3)",
                "Bus-5 exclusively, because radial feeder (3,5) retains full impedance coupling when open",
                "Only Bus-0 PCC substation, because DistFlow voltage drop skips intermediate buses",
                "Bus-4 only, because BESS buses absorb all reactive power drops instantaneously",
            ],
            0,
        ),
    ]
    out: list[dict[str, Any]] = []
    for i in range(n_samples):
        q, opts, correct = templates[i % len(templates)]
        idxs = list(range(len(opts)))
        rng.shuffle(idxs)
        shuffled = [opts[j] for j in idxs]
        new_ans = idxs.index(correct)
        out.append(
            {
                "id": f"iot_rca_{i:04d}",
                "question": f"[Case #{i + 1}] {q}",
                "choices": shuffled,
                "answer_idx": new_ans,
            }
        )
    return out


def disjoint_eval(wave, env, seed):
    """Keep Wake and the main RNG unchanged. Resample collisions at the same hop."""
    seen = {x["prompt_text"] for x in wave["wake_scenarios"]}
    changed = []
    for i, row in enumerate(wave["eval_scenarios"]):
        if row["prompt_text"] in seen:
            rng = random.Random(f"{seed}:{row['scenario_id']}")
            for _ in range(128):
                # Same index preserves scenario ID and difficulty in all three domains.
                new = env.generate_wave_scenarios(wave["regime"], i + 1, rng, "eval")[-1]
                if new.prompt_text not in seen:
                    if new.scenario_id != row["scenario_id"] or new.hop_difficulty != row["hop_difficulty"]:
                        raise ValueError("Changed scenario ID or hop")
                    wave["eval_scenarios"][i] = row = new.to_dict()
                    changed.append(new.scenario_id)
                    break
            else:
                raise ValueError(f"Cannot separate {row['scenario_id']}")
        seen.add(row["prompt_text"])
    return changed


def prepare_all_benchmarks(
    cfg: dict[str, Any],
    mode: str = "full",
    force: bool = False,
    allow_offline_smoke_synth: bool = False,
) -> dict[str, Any]:
    """Prepare 3-domain physical evolution streams + Zero-Shot N-1 Rewiring + Public Benchmarks."""
    proj_root = get_project_root(cfg)
    os.environ.setdefault("HF_HOME", str(proj_root / "hf_cache"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(proj_root / "hf_cache" / "datasets"))

    if mode != "smoke" and allow_offline_smoke_synth:
        raise ValueError("Hard Validation Gate forbids offline synthetic fallback outside smoke mode.")

    schema = str(cfg.get("schema_version", "iotj_v1.0"))
    out_dir = get_datasets_dir(cfg, mode)
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists() and not force:
        cached = _load_json(manifest_path)
        if cached.get("schema_version") == schema:
            return cached

    mode_cfg = cfg["modes"][mode]
    num_waves = int(mode_cfg["num_waves"])
    n_wake = int(mode_cfg["wake_per_domain"])
    n_eval = int(mode_cfg["eval_per_domain"])
    n_rewire = int(mode_cfg["rewire_eval_per_domain"])
    seed = int(cfg.get("seed", 2026))
    rng = random.Random(seed + (101 if mode == "smoke" else (202 if mode == "pilot" else 303)))

    registry = build_domain_registry(cfg)
    domain_files: dict[str, str] = {}
    rewired_files: dict[str, str] = {}
    eval_counts: dict[str, int] = {}
    rewire_counts: dict[str, int] = {}

    changes = {}
    for d_name, env in registry.items():
        regimes = env.build_regimes(num_waves)
        waves_data: list[dict[str, Any]] = []
        for reg in regimes:
            wk = [x.to_dict() for x in env.generate_wave_scenarios(reg, n_wake, rng, "wake")]
            ev = [x.to_dict() for x in env.generate_wave_scenarios(reg, n_eval, rng, "eval")]
            waves_data.append({"regime": reg, "wake_scenarios": wk, "eval_scenarios": ev})
        if mode == "full" and schema.startswith("iotj_v1.7a_disjoint"):
            changes[d_name] = [sid for w in waves_data for sid in disjoint_eval(w, env, seed)]
        fp = out_dir / f"domain_{d_name}.json"
        _save_json(fp, waves_data)
        domain_files[d_name] = fp.name
        eval_counts[d_name] = sum(len(w["eval_scenarios"]) for w in waves_data)

        # Zero-Shot N-1 Topology Rewiring test set evaluated after final wave
        final_reg = regimes[-1]
        rw_items = [x.to_dict() for x in env.generate_rewired_scenarios(final_reg, n_rewire, rng)]
        rw_fp = out_dir / f"rewired_{d_name}.json"
        _save_json(rw_fp, rw_items)
        rewired_files[d_name] = rw_fp.name
        rewire_counts[d_name] = len(rw_items)

    oran_items, oran_src = _prepare_oranbench(int(mode_cfg["oranbench_size"]), seed, allow_offline_smoke_synth)
    rca_items = _build_iot_rca_audit(int(mode_cfg["rca_audit_size"]), seed)
    mmlu_items, anchor_prompts, mmlu_src = _prepare_mmlu_pro(int(mode_cfg["mmlu_size"]), seed, allow_offline_smoke_synth)
    ifeval_items, ifeval_src = _prepare_ifeval(int(mode_cfg["ifeval_size"]), seed, allow_offline_smoke_synth)

    _save_json(out_dir / "oranbench.json", oran_items)
    _save_json(out_dir / "iot_rca_audit.json", rca_items)
    _save_json(out_dir / "mmlu_pro.json", mmlu_items)
    _save_json(out_dir / "nullspace_anchors.json", anchor_prompts)
    _save_json(out_dir / "ifeval.json", ifeval_items)

    manifest = {
        "schema_version": schema,
        "mode": mode,
        "num_waves": num_waves,
        "domain_eval_counts": eval_counts,
        "rewire_eval_counts": rewire_counts,
        "oranbench_source": oran_src,
        "oranbench_total": len(oran_items),
        "iot_rca_total": len(rca_items),
        "mmlu_source": mmlu_src,
        "mmlu_total": len(mmlu_items),
        "ifeval_source": ifeval_src,
        "ifeval_total": len(ifeval_items),
    }
    if changes:
        manifest.update(resampled_eval_ids=changes, split_policy="within-wave unique eval disjoint from wake")
    _save_json(manifest_path, manifest)
    return manifest


def load_benchmarks(cfg: dict[str, Any], mode: str = "full", allow_offline_smoke_synth: bool = False) -> dict[str, Any]:
    out_dir = get_datasets_dir(cfg, mode)
    manifest_path = out_dir / "manifest.json"
    schema = str(cfg.get("schema_version", "iotj_v1.0"))
    need_prep = not manifest_path.exists()
    if not need_prep:
        try:
            need_prep = _load_json(manifest_path).get("schema_version") != schema
        except Exception:  # noqa: BLE001
            need_prep = True
    if need_prep:
        prepare_all_benchmarks(cfg, mode=mode, force=True, allow_offline_smoke_synth=allow_offline_smoke_synth)

    return {
        "manifest": _load_json(manifest_path),
        "domains": {
            "telecom_oran": _load_json(out_dir / "domain_telecom_oran.json"),
            "edge_mec_k8s": _load_json(out_dir / "domain_edge_mec_k8s.json"),
            "industrial_microgrid": _load_json(out_dir / "domain_industrial_microgrid.json"),
        },
        "rewired": {
            "telecom_oran": _load_json(out_dir / "rewired_telecom_oran.json"),
            "edge_mec_k8s": _load_json(out_dir / "rewired_edge_mec_k8s.json"),
            "industrial_microgrid": _load_json(out_dir / "rewired_industrial_microgrid.json"),
        },
        "oranbench": _load_json(out_dir / "oranbench.json"),
        "iot_rca_audit": _load_json(out_dir / "iot_rca_audit.json"),
        "mmlu_pro": _load_json(out_dir / "mmlu_pro.json"),
        "nullspace_anchors": (
            _load_json(out_dir / "nullspace_anchors.json")
            if (out_dir / "nullspace_anchors.json").exists()
            else list(DEFAULT_DISJOINT_ANCHOR_PROMPTS)
        ),
        "ifeval": _load_json(out_dir / "ifeval.json"),
    }
