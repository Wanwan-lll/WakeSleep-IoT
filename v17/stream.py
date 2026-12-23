"""Run one paired stream from a clean initial state, with no resets between waves."""
import hashlib
import json
import os
import random
import statistics
import time
from collections import deque

import yaml

from common.env_resolver import REPO_ROOT, get_datasets_dir, load_a_config, load_config
from v17.mec import Plant, incidents, percentile, rule, workload

ROOT = REPO_ROOT / "local_run_data" / "v17"


def config(mode="pilot"):
    cfg = yaml.safe_load((REPO_ROOT / "configs/engineering.yaml").read_text(encoding="utf-8"))
    pilot = cfg.pop("pilot")
    cfg.update(mode=mode, source_steps=cfg["steps_per_wave"], source_waves=cfg["waves"],
               wave_ids=list(range(1, cfg["waves"] + 1)))
    if mode == "pilot":
        cfg["k8s"].update(pilot.pop("k8s"))
        cfg.update(pilot)
        cfg["waves"] = len(cfg["wave_ids"])
    elif mode != "full":
        raise ValueError(mode)
    elif os.getenv("WAKESLEEP_PAPER_B") == "1":
        cfg.update(paper={"wake_tokens": 512, "teacher_tokens": 1280,
                          "teacher_style": 0, "lr_scale": 1.0},
                   gpu_sources=["alibaba"])
    if (cfg["wave_ids"] != sorted(set(cfg["wave_ids"])) or not cfg["wave_ids"]
            or not 1 <= cfg["wave_ids"][0] <= cfg["wave_ids"][-1] <= cfg["source_waves"]
            or not 1 <= cfg["steps_per_wave"] <= cfg["source_steps"]):
        raise ValueError("Invalid wave sample")
    return cfg


def run_root(cfg):
    return ROOT / cfg["mode"] / fingerprint(cfg)


def encode(d):
    return json.dumps(d, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(encode(obj) + b"\n")
    tmp.replace(path)


def retention_prompts(root, mode):
    """B needs only 20 MMLU-Pro prompts. Never build the A benchmark to get them."""
    path = root / "anchors.json"
    if path.exists():
        return json.loads(path.read_bytes())["prompts"]
    cfg = load_config()
    # The pinned full A split has the same first 20 MMLU-Pro examples.
    caches = [(load_a_config(), "full")]
    caches.extend((cfg, key) for key in dict.fromkeys((mode, "pilot", "full")))
    for cache_config, cache_mode in caches:
        folder = get_datasets_dir(cache_config, cache_mode)
        data, manifest = folder / "mmlu_pro.json", folder / "manifest.json"
        if data.is_file() and manifest.is_file():
            meta = json.loads(manifest.read_bytes())
            if meta.get("mmlu_source") == "TIGER-Lab/MMLU-Pro":
                rows = json.loads(data.read_bytes())
                if len(rows) >= 20:
                    break
    else:
        from iot_domains.benchmark_loader import _prepare_mmlu_pro
        rows, _ = _prepare_mmlu_pro(20, cfg["seed"], allow_smoke_synth=False)
    prompts = [row["question"] for row in rows[:20]]
    if len(prompts) != 20 or not all(prompts):
        raise ValueError("Expected 20 MMLU-Pro retention prompts")
    save(path, dict(source="TIGER-Lab/MMLU-Pro", prompts=prompts))
    return prompts


def fingerprint(cfg):
    h = hashlib.sha256(encode(cfg))
    for pattern in ("configs/mec_trace.json", "configs/experiment.yaml", "iot_domains/*.py",
                    "core/*.py", "baselines/*.py", "common/*.py", "v17/*.py"):
        for p in sorted(REPO_ROOT.glob(pattern)):
            h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


class Link:
    """Virtual application link. No model calls while disconnected."""
    def __init__(self, spec, seed):
        self.spec, self.seed = spec, seed

    def online(self, wave, t):
        lo, hi = self.spec.get("offline", (0, 0))
        return (not lo <= wave <= hi and
                random.Random(self.seed * 10000 + t).random() >= self.spec.get("drop", 0))

    def seconds(self, n):
        return self.spec["rtt_ms"] / 1000 + n * 8 / (1000 * self.spec["kbps"])


class Sync:
    """In-memory FIFO of sampled incidents and verified teaching records."""
    def __init__(self):
        self.upload, self.download = deque(), deque()
        self.sample = []

    def record(self, sc, severity):
        if severity > 0:
            self.sample.append((severity, sc))

    def flush(self, cfg, link, engine, row):
        # Reserve half the window's case capacity to catch up after outages.
        cases = cfg["teacher_cases"]
        selected = sorted(self.sample, key=lambda x: -x[0])[:max(1, cases // 2)]
        self.upload.extend(sc for _, sc in selected)
        self.sample.clear()
        budget = cfg["sync_window_s"] if row["online"] else 0.
        upload = []
        row.update(enqueued=len(selected), backlog_before=len(self.upload) + len(self.download))
        reserved = sum(link.seconds(len(encode(ch))) for _, ch in list(self.download)[:cases])
        while self.upload and len(upload) < cases:
            size = len(encode(self.upload[0].to_dict()))
            cost = link.seconds(size)
            if cost + reserved > budget:
                break
            upload.append(self.upload.popleft())
            budget -= cost
            row["up_bytes"] += size
        if upload:
            chains, stats = engine.teach(upload)
            row.update(stats)
            if len(chains) != len(upload):
                raise RuntimeError("Teacher did not return one record per observation")
            for sc, chain in zip(upload, chains):
                if chain:
                    self.download.append((sc, chain))
        ready = []
        while self.download and len(ready) < cases:
            size = len(encode(self.download[0][1]))
            cost = link.seconds(size)
            if cost > budget:
                break
            budget -= cost
            row["down_bytes"] += size
            ready.append(self.download.popleft())
        row.update(uploaded=len(upload), delivered=len(ready),
                   backlog=len(self.upload) + len(self.download),
                   sync_link_s=cfg["sync_window_s"] - budget if row["online"] else 0.)
        if ready:
            result = engine.sleep(ready, row["wave"])
            if isinstance(result, dict) and result.get("rolled_back"):
                row["rejected_update"] = result
            else:
                row["sleep"] = result


def paper_prompt(sc):
    sc.prompt_text += (
        "\nCheck CPU, P99, compression and memory on all 8 services. "
        "Multiple nonadjacent services can be overloaded together. "
        "Use neighbor_adjustments for any other affected service. "
        "Use compact JSON with quoted service keys and only changed fields."
    )
    return sc


def run(cfg, method, source, seed, condition, folder, engine=None, cluster=None):
    folder.mkdir(parents=True, exist_ok=True)
    plant = Plant()
    sync = Sync()
    link = Link(cfg["links"][condition], seed)
    remote = method in ("cloud31b_direct", "remote_rule")
    learning = engine is not None and engine.learning
    rows = []
    with (folder / "steps.jsonl").open("wb") as log:
        for t, (w, rates) in enumerate(workload(cfg, source, seed)):
            start = time.perf_counter()
            live = cluster.observe(w, rates) if cluster else None
            sc, row = plant.observe(t, w, rates, live)
            if cfg.get("paper") and not live:
                paper_prompt(sc)
            row.update(t=t, wave=w, online=link.online(w, t), up_bytes=0, down_bytes=0,
                       timeout=False, link_s=0., policy_ms=None)
            if engine:
                row["model_version"] = engine.version
            if remote:
                n = len(encode({"prompt": sc.prompt_text}))
                row["up_bytes"] = n if row["online"] else 0
                row["link_s"] = link.seconds(n)
                row["timeout"] = not row["online"] or row["link_s"] > cfg["direct_deadline_s"]
            action = {}
            if not row["timeout"]:
                then = time.perf_counter()
                if engine:
                    action, extra = engine.wake(sc)
                    row.update(extra)
                else:
                    action = rule(method, plant.env, sc)
                row["policy_ms"] = (time.perf_counter() - then) * 1000
                if remote:
                    row["down_bytes"] = len(encode(action))
                    row["link_s"] = link.seconds(row["up_bytes"] + row["down_bytes"])
                    row["timeout"] = row["link_s"] > cfg["direct_deadline_s"] or row.get("rpc_error", False)
            if row["timeout"]:
                row["link_s"] = cfg["direct_deadline_s"]
                action = {}  # hold last configuration
            if cluster and remote:
                time.sleep(row["link_s"])
            row["action"] = action
            if cluster:
                row.update(cluster.apply(sc, action))
            else:
                row.update(plant.commit(sc, action))
            if learning:
                if cluster:
                    severity = row["sla_services"]
                else:
                    severity = row["violation"] + int(not row["projected_pass"])
                sync.record(sc, severity)
                if (t + 1) % cfg["steps_per_wave"] == 0:
                    sync.flush(cfg, link, engine, row)
                    if cluster:
                        time.sleep(row["sync_link_s"])
                    row["resources"] = engine.resources()
            row["wall_s"] = time.perf_counter() - start
            if cluster:
                time.sleep(max(0., cfg["step_s"] - row["wall_s"]))
                row["interval_s"] = time.perf_counter() - start
            rows.append(row)
            log.write(encode(row) + b"\n")
            log.flush()
            if cfg.get("paper") and (t+1) % cfg["steps_per_wave"] == 0:
                print(f"W{w} valid={sum(bool(a.get('valid')) for a in rows)}/{t+1} "
                      f"uploaded={row.get('uploaded', 0)} delivered={row.get('delivered', 0)} "
                      f"version={row.get('sleep', {}).get('version', row.get('model_version'))}", flush=True)
    if cluster:
        cluster.observe(w, rates, finish=True)
    out = summarize(cfg, rows)
    if cluster:
        samples = [json.loads(line) for line in (folder / "requests.jsonl").read_bytes().splitlines()]
        out.update(http_summary(cfg, samples, rows))
        if not out["http_requests"] or out["http_requests"] == out["http_errors"]:
            raise RuntimeError("No successful HTTP measurements. Inspect the driver and Service DNS.")
    out.update(method=method, source=source, seed=seed, link=condition, mode=cfg["mode"],
               execution="k8s" if cluster else "simulation", schema=cfg["version"],
               fingerprint=fingerprint(cfg), steps=len(rows))
    if engine:
        out["deployment"] = engine.deployment
        out["no_update"] = learning and not out["sleep_count"]
        out["offline_http_bytes"] = sum(r.get("http_tx", 0) + r.get("http_rx", 0)
                                        for r in rows if not r["online"])
        if learning:
            out["updates_used"] = sum("sleep" in a and a["sleep"]["version"] == b["model_version"]
                                      for a, b in zip(rows, rows[1:]))
            if condition == "recovery":
                lo, hi = link.spec["offline"]
                out["reconnected_update_used"] = any(
                    a["wave"] > hi and "sleep" in a and a["sleep"]["version"] == b["model_version"]
                    and any(lo <= w <= hi for w in a["sleep"]["training_waves"])
                    for a, b in zip(rows, rows[1:]))
    save(folder / "summary.json", out)
    return out


def http_summary(cfg, samples, rows=None):
    """Use all measured intervals, including intervals while training or scaling."""
    target = cfg["k8s"]["target_ms"]
    rounds = [dict(sla_services=sum(m["errors"] > 0 or m["p99_ms"] > target for m in r["services"]),
                   interval_s=r["elapsed"]) for r in samples]
    incidents_http = incidents(rounds, cfg["stable_steps"], 0)
    times = [e["recovery_s"] for e in incidents_http if e["recovery_s"] is not None]
    offline_sla = sum(m["interval_s"] for m, r in zip(rounds, samples)
                      if m["sla_services"] and rows and not rows[r["seq"]-1]["online"])
    return dict(offline_sla_s=offline_sla, http_requests=sum(m["count"] for r in samples for m in r["services"]),
                http_errors=sum(m["errors"] for r in samples for m in r["services"]),
                failovers=sum(m["failovers"] for r in samples for m in r["services"]),
                measured_s=sum(r["interval_s"] for r in rounds),
                sla_s=sum(r["interval_s"] for r in rounds if r["sla_services"]),
                service_sla_s=sum(r["interval_s"]*r["sla_services"] for r in rounds),
                incidents=len(incidents_http), censored=len(incidents_http)-len(times),
                recovery_median_s=statistics.median(times) if times else None)


def summarize(cfg, rows):
    seconds = cfg["step_s"]
    episodes = incidents(rows, cfg["stable_steps"], seconds)
    times = [e["recovery_s"] for e in episodes if e["recovery_s"] is not None]
    durations = [r.get("interval_s", seconds) for r in rows]
    latency = [r["policy_ms"] for r in rows if r["policy_ms"] is not None]
    flips = 0
    previous = [0] * 8
    for r in rows:
        for i, d in enumerate(r["delta"]):
            if d:
                flips += int(previous[i] * d < 0)
                previous[i] = d
    result = dict(sla_s=sum(s for s, r in zip(durations, rows) if r["sla_services"]),
                  service_sla_s=sum(s*r["sla_services"] for s, r in zip(durations, rows)),
                  replica_s=sum(s*sum(r["replicas"]) for s, r in zip(durations, rows)),
                  incidents=len(episodes), censored=len(episodes)-len(times),
                  recovery_median_s=statistics.median(times) if times else None,
                  changes=sum(r["changed"] for r in rows), scale_reversals=flips,
                  timeouts=sum(r["timeout"] for r in rows), offline_ticks=sum(not r["online"] for r in rows),
                  virtual_link_s=sum(r["link_s"]+r.get("sync_link_s", 0.) for r in rows),
                  policy_qps=len(latency)*1000/sum(latency) if sum(latency) else None,
                  **{f"p{q}_ms": percentile(latency, q/100) for q in (50, 95, 99)})
    result.update(offline_sla_s=sum(s for s, r in zip(durations, rows) if r["sla_services"] and not r["online"]),
                  virtual_control_p95_ms=percentile([(r["policy_ms"] or 0) + r["link_s"] * 1000 for r in rows], .95))
    if "http" not in rows[0]:
        result.update(host_gib_s=round(sum(r["host_gi"] for r in rows)*seconds, 3),
                      constraints_s=sum(r["constraints_failed"] for r in rows)*seconds,
                      unsafe_s=sum(r["hw_failed"] for r in rows)*seconds,
                      raw_pass=sum(r["raw_pass"] for r in rows),
                      projected_pass=sum(r["projected_pass"] for r in rows))
    else:
        result.update(scale_errors=sum(len(r["scale_errors"]) for r in rows),
                      rejected_targets=sum(len(r["rejected"]) for r in rows),
                      overruns=sum(r["wall_s"] > seconds for r in rows))
    for k in ("up_bytes", "down_bytes", "uploaded", "delivered", "http_tx", "http_rx", "rpc_error"):
        result[k] = sum(r.get(k, 0) for r in rows)
    result.update(backlog_peak=max(r.get("backlog", 0) for r in rows),
                  backlog_end=rows[-1].get("backlog", 0),
                  sleep_count=sum("sleep" in r for r in rows))
    sleeps = [r["sleep"] for r in rows if "sleep" in r]
    drills = [s["activation"] for s in sleeps if "activation" in s]
    resources = [r["resources"] for r in rows if "resources" in r]
    result.update(train_s=sum(s["train_s"] for s in sleeps),
                  train_peak_gib=max((s["peak_gib"] for s in sleeps), default=None),
                  train_wh=sum(s["energy_wh"] for s in sleeps)
                  if sleeps and all(s["energy_wh"] is not None for s in sleeps) else None,
                  update_bytes=sum(d["bytes_received"] for d in drills) if drills else None,
                  switch_block_s=sum(d["switch_block_s"] for d in drills) if drills else None,
                  rollback_s=sum(d["rollback_s"] for d in drills) if drills else None,
                  rollback_ok=all(d["rollback_success"] for d in drills) if drills else None,
                  final_state_bytes=resources[-1]["state_bytes"] if resources else None)
    if rows[0].get("model_version") is not None:
        after = [r for r in rows if r["wave"] >= 17]
        result["first_update_after_w16"] = next((r["wave"] for r in after if "sleep" in r), None)
        result["first_empty_after_w16"] = next((r["wave"] for r in after if r.get("backlog") == 0), None)
    return result
