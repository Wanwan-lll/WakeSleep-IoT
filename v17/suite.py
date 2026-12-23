"""Pilot or full matrix. A job is always a complete trajectory."""
import argparse
import csv
import itertools
import json
import signal
import subprocess
import sys
from pathlib import Path

from v17.stream import config, run, run_root


def jobs(cfg, group):
    if group == "k8s":
        return itertools.product(cfg["k8s"]["methods"], ["alibaba"], cfg["seeds"], cfg["k8s"]["links"])
    return itertools.product(cfg[group], cfg.get(group+"_sources", cfg["sources"]), cfg["seeds"],
                             cfg.get(group+"_links", cfg["links"]))


def path(root, group, job):
    return root / group / "_".join(map(str, job))


def report(root, cfg, group, output):
    all_runs = []
    for job in jobs(cfg, group):
        p = path(root, group, job) / "summary.json"
        if p.exists():
            record = json.loads(p.read_bytes())
            if record["steps"] != cfg["waves"] * cfg["steps_per_wave"]:
                raise ValueError(f"Incomplete trajectory {p}")
            deploy = record.pop("deployment", {})
            for k in ("parameters", "state_bytes", "load_s", "ready_s"):
                record["initial_" + k] = deploy.get(k)
            all_runs.append(record)
    if all_runs:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=sorted(set().union(*all_runs)), lineterminator="\n")
            writer.writeheader()
            writer.writerows(all_runs)
    return len(all_runs)


def execute(cfg, group, job, folder, url, context):
    method, source, seed, condition = job
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("teacher.jsonl", "requests.jsonl"):
        if (folder / name).exists():
            (folder / name).write_bytes(b"")
    engine = cluster = None
    if method in cfg["gpu"]:
        from v17.gpu import Engine
        settings = None
        if cfg.get("paper"):
            from v17.selfcheck import frozen
            settings = frozen(folder.parent.parent, cfg)["settings"]
        engine = Engine(method, seed, url, folder, cfg["mode"], paper=settings)
    if group == "k8s":
        from v17.kube import Testbed
        cluster = Testbed(context, cfg["k8s"], folder)
        cluster.setup()
    try:
        return run(cfg, method, source, seed, condition, folder, engine, cluster)
    finally:
        if cluster:
            cluster.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=["cpu", "gpu", "k8s"])
    ap.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--context")
    ap.add_argument("--url", default="http://127.0.0.1:8025/v1/chat/completions")
    ap.add_argument("--index", type=int)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if args.group == "k8s":
        def stop(signum, frame):
            raise SystemExit(128 + signum)
        signal.signal(signal.SIGTERM, stop)
    cfg = config(args.mode)
    root = run_root(cfg)
    work = list(jobs(cfg, args.group))
    if args.index is not None and not 0 <= args.index < len(work):
        ap.error("Trajectory index out of range")
    if not args.report_only:
        if args.group == "k8s" and not args.context:
            ap.error("Use --context with a dedicated Kubernetes test cluster")
        for i, job in enumerate(work):
            if args.index is not None and i != args.index:
                continue
            folder = path(root, args.group, job)
            if (folder / "summary.json").exists():
                continue
            print(f"{args.group} {i+1}/{len(work)} {folder.name}", flush=True)
            if args.group != "cpu" and args.index is None:
                subprocess.run([sys.executable, "-m", "v17.suite", *sys.argv[1:], "--index", str(i)], check=True)
            else:
                execute(cfg, args.group, job, folder, args.url, args.context)
    if args.index is None:
        out = args.output or root / (args.group + ".csv")
        n = report(root, cfg, args.group, out)
        print(f"Completed {n}/{len(work)}. {out}")
        if n != len(work):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
