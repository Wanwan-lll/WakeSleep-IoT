"""Stateful MEC replay with five CPU controllers and a simulated control channel."""
import json
import random
import statistics

from .mec import Plant, incidents, rule, workload

POLICIES = ("hold", "local_rule_guardrail", "multi_rule", "reactive", "remote_rule")
LINKS = {
    "normal":        dict(rtt_ms=40, kbps=10000),
    "high_rtt":      dict(rtt_ms=900, kbps=10000),
    "limited":       dict(rtt_ms=40, kbps=8),
    "random":        dict(rtt_ms=40, kbps=10000, drop=0.30),
    "prolonged":     dict(rtt_ms=40, kbps=10000, offline=(9, 20)),
    "recovery":      dict(rtt_ms=40, kbps=10000, offline=(9, 16)),
}
STEP_S = 10
DEADLINE_S = 2
STABLE_TICKS = 3
# The full remote controller uses a fixed instruction suffix. Account for its
# serialized UTF-8 length without sending prompts or making network requests.
FULL_SUFFIX_BYTES = 241


def schedule(mode):
    if mode not in ("full", "pilot"):
        raise ValueError(mode)
    pilot = mode == "pilot"
    return dict(source_waves=20, source_steps=12, step_s=STEP_S,
                steps_per_wave=6 if pilot else 12,
                wave_ids=[1, 8, 9, 13, 17, 20] if pilot else list(range(1, 21)))


def payload_size(obj):
    return len(json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode())


def replay(method, link="normal", mode="pilot", seed=2026, trace=None):
    if method not in POLICIES or link not in LINKS:
        raise ValueError((method, link))
    spec, plant = LINKS[link], Plant()
    first, last = spec.get("offline", (0, 0))

    def seconds(size):
        return spec["rtt_ms"] / 1000 + size * 8 / (1000 * spec["kbps"])

    source = "alibaba" if trace is not None else "synthetic"
    for t, (wave, rates) in enumerate(workload(schedule(mode), source, seed, trace)):
        case, row = plant.observe(t, wave, rates)
        online = (not first <= wave <= last and
                  random.Random(seed * 10000 + t).random() >= spec.get("drop", 0))
        remote = method == "remote_rule"
        up = down = 0
        timeout = False
        if remote:
            size = payload_size({"prompt": case.prompt_text})
            if mode == "full":
                size += FULL_SUFFIX_BYTES
            up = size if online else 0
            timeout = not online or seconds(up) > DEADLINE_S
        action = {}
        if not timeout:
            action = rule(method, plant.env, case)
            if remote:
                down = payload_size(action)
                timeout = seconds(up + down) > DEADLINE_S
        if timeout:
            action = {}
        delay = DEADLINE_S if timeout else seconds(up + down) if remote else 0.0
        row.update(t=t, wave=wave, online=online, up_bytes=up, down_bytes=down,
                   timeout=timeout, link_s=delay, action=action)
        row.update(plant.commit(case, action))
        yield row


def summarize(rows):
    if not rows or any(r["t"] != i for i, r in enumerate(rows)):
        raise ValueError("Expected a nonempty sequence starting at tick zero")
    episodes = incidents(rows, STABLE_TICKS, STEP_S)
    durations = [e["recovery_s"] for e in episodes if e["recovery_s"] is not None]
    prev, flips = [0] * 8, 0
    for row in rows:
        for i, change in enumerate(row["delta"]):
            if change:
                flips += int(prev[i] * change < 0)
                prev[i] = change
    return dict(
        steps=len(rows),
        sla_s=sum(bool(r["sla_services"]) for r in rows) * STEP_S,
        service_sla_s=sum(r["sla_services"] for r in rows) * STEP_S,
        replica_s=sum(sum(r["replicas"]) for r in rows) * STEP_S,
        incidents=len(episodes), censored=len(episodes) - len(durations),
        recovery_median_s=statistics.median(durations) if durations else None,
        changes=sum(r["changed"] for r in rows), scale_reversals=flips,
        timeouts=sum(r["timeout"] for r in rows),
        offline_ticks=sum(not r["online"] for r in rows),
        offline_sla_s=sum(bool(r["sla_services"]) and not r["online"] for r in rows) * STEP_S,
        virtual_link_s=sum(r["link_s"] for r in rows),
        up_bytes=sum(r["up_bytes"] for r in rows),
        down_bytes=sum(r["down_bytes"] for r in rows),
        constraints_s=sum(r["constraints_failed"] for r in rows) * STEP_S,
        unsafe_s=sum(r["hw_failed"] for r in rows) * STEP_S,
        raw_pass=sum(r["raw_pass"] for r in rows),
        projected_pass=sum(r["projected_pass"] for r in rows),
    )
