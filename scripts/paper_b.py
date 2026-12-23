"""Collect the paper's 20-wave MEC experiment without any A jobs."""
import hashlib
import json
import os

from v17.mec import incidents
from v17.stream import config, fingerprint, run_root, save
from v17.suite import jobs, path


def compact(folder, cfg):
    summary = json.loads((folder/"summary.json").read_bytes())
    rows = [json.loads(line) for line in (folder/"steps.jsonl").read_bytes().splitlines()]
    if (summary["mode"] != "full" or summary["steps"] != 240 or len(rows) != 240
            or any((r["t"], r["wave"]) != (i, i//12+1) for i, r in enumerate(rows))):
        raise ValueError(f"Invalid trajectory {folder}")
    if summary.get("offline_http_bytes", 0):
        raise ValueError(f"Offline HTTP traffic {folder}")
    track = [[r[k] for k in ("rps", "online", "topology", "phase")] for r in rows]
    summary["schedule_sha256"] = hashlib.sha256(json.dumps(track).encode()).hexdigest()
    summary["events"] = incidents(rows, cfg["stable_steps"], cfg["step_s"])
    summary["sla_steps"] = [int(bool(r["sla_services"])) for r in rows]
    assert sum(summary["sla_steps"])*10 == summary["sla_s"]
    assert sum(e["recovery_s"] is None for e in summary["events"]) == summary["censored"]
    summary["valid_actions"] = sum(r["valid"] for r in rows)
    summary["teacher_rejected"] = sum(r.get("rejected", 0) for r in rows)
    summary["train_waves"] = [[r["wave"], r["sleep"]["training_waves"]] for r in rows if "sleep" in r]
    # Audit only: never discard poor test outcomes or use them to retune.
    flags = []
    if summary["method"] in cfg["gpu"]:
        if summary["valid_actions"] < .95 * sum(not r["timeout"] for r in rows):
            flags.append("output")
        if summary["rpc_error"]:
            flags.append("rpc")
    if "updates_used" in summary:
        if summary["uploaded"] and summary["teacher_rejected"] > .2 * summary["uploaded"]:
            flags.append("teacher")
        if not summary["updates_used"]:
            flags.append("no_update")
        if summary.get("reconnected_update_used") is False:
            flags.append("reconnect")
    summary["audit_flags"] = flags
    return summary


def snapshot(root, cfg, finished=None):
    # Keep a compact, atomically replaced copy for download even during long runs.
    from v17.selfcheck import frozen
    lock = frozen(root,cfg) if (root/"frozen.json").exists() else None
    if finished:
        group, name = finished.split("_", 1)
        if group == "gpu":
            folder = root/group/name
            r = compact(folder, cfg)
            save(folder/"paper.json", r)
            print("[paper]", name, {k:r.get(k) for k in (
                "sla_s", "replica_s", "scale_reversals", "valid_actions", "delivered",
                "updates_used", "reconnected_update_used", "audit_flags")}, flush=True)
    records = []
    fp = fingerprint(cfg)
    for group in ("cpu", "gpu"):
        for job in jobs(cfg, group):
            folder = path(root, group, job)
            if not (folder/"summary.json").exists():
                continue
            short = folder/"paper.json"
            if not short.exists():
                save(short, compact(folder, cfg))
            rec = json.loads(short.read_bytes())
            if group == "gpu" and (not lock or rec["deployment"].get("paper_settings") != lock["settings"]):
                raise ValueError(f"Mixed calibration settings in {folder}")
            if rec["fingerprint"] != fp or tuple(rec[k] for k in ("method","source","seed","link")) != job:
                raise ValueError(folder)
            records.append(rec)
    save(root/"paper_b.json", dict(fingerprint=fp, config=cfg, frozen=lock, records=records))
    print(f"[paper] {len(records)} full trajectories in {root/'paper_b.json'}", flush=True)


if __name__ == "__main__":
    os.environ["WAKESLEEP_PAPER_B"] = "1"
    cfg = config("full")
    snapshot(run_root(cfg), cfg)
