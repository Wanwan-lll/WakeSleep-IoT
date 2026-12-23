"""Schedule the three-domain suite (A) or the continuous MEC replay (B)."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from contextlib import contextmanager, nullcontext
from urllib.request import ProxyHandler, build_opener

from common.env_resolver import load_a_config, load_config, resolve_model_path
from v17.stream import ROOT, config, retention_prompts, run_root, save
from v17.suite import jobs, path


@contextmanager
def teacher(device, root):
    cfg = load_config()
    spec = cfg["teacher"]
    base = f"http://127.0.0.1:{spec['port']}/v1"
    opener = build_opener(ProxyHandler({}))

    def serving():
        try:
            with opener.open(base + "/models", timeout=4) as response:
                if spec["served_name"] not in {x["id"] for x in json.load(response)["data"]}:
                    raise ValueError("Teacher model name mismatch")
                return True
        except OSError:
            return False

    proc = None
    try:
        if not serving():
            with (root / "teacher.log").open("w") as logfile:
                proc = subprocess.Popen(
                    ["vllm", "serve", resolve_model_path("teacher", cfg),
                     "--served-model-name", spec["served_name"], "--host", "127.0.0.1",
                     "--port", str(spec["port"]), "--dtype", "bfloat16", "--enforce-eager",
                     "--max-model-len", "4096", "--gpu-memory-utilization", "0.90"],
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=device), stdout=logfile, stderr=subprocess.STDOUT)
            deadline = time.monotonic()+1800
            while not serving():
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"Cannot start teacher. See {root / 'teacher.log'}")
                time.sleep(5)
        yield base + "/chat/completions"
    finally:
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def legacy_root():
    # Changes to the B sampling schedule must not invalidate completed A methods.
    return ROOT / "full" / "a" / load_a_config()["schema_version"]


def legacy(method, url, root):
    from iot_domains.benchmark_loader import load_benchmarks
    from scripts.methods import build_method_specs
    cfg = load_a_config()
    bm = load_benchmarks(cfg, "full")
    result = build_method_specs()[method][1](cfg, bm, "full", url, "cuda:0")
    result["schema_version"] = cfg["schema_version"]
    save(root / "legacy" / (method + ".json"), result)


def legacy_jobs(root):
    from scripts.methods import FULL_METHODS
    queue = []
    for method in FULL_METHODS:
        destination = root / "legacy" / (method+".json")
        if not destination.exists():
            queue.append((f"legacy_{method}", ["v17.launch", "--experiment", "a", "--mode", "full",
                                               "--legacy-method", method]))
    return queue


def pending(cfg, group, root, context=None):
    queue = []
    matrix = list(jobs(cfg, group))
    def priority(item):
        i, (_, source, seed, link) = item
        if cfg.get("paper"):
            return (link not in ("recovery", "normal"), seed, link != "recovery", i)
        return (seed, source != "alibaba", list(cfg["links"]).index(link), i)
    for i, job in sorted(enumerate(matrix), key=priority):
        p = path(root, group, job)
        if not (p / "summary.json").exists():
            cmd = ["v17.suite", group, "--mode", cfg["mode"], "--index", str(i)]
            if group == "k8s":
                cmd += ["--context", context]
            queue.append((group + "_" + p.name, cmd))
    return queue


def schedule(root, devices, url, queue, k8s, on_complete=None, timeout_s=None):
    running, failures, started = {}, [], {}
    try:
        while queue or running or k8s:
            for device in devices:
                if device in running:
                    proc, name = running[device]
                    if proc.poll() is None:
                        if timeout_s is None or time.monotonic()-started[device] < timeout_s:
                            continue
                        print(f"Timeout on {name} after {timeout_s}s", flush=True)
                        proc.kill()
                        proc.wait()
                    del running[device]
                    if proc.returncode:
                        failures.append(name)
                    elif on_complete:
                        on_complete(name)
                    print(f"GPU {device} {name} exit={proc.returncode}", flush=True)
                tasks = k8s if device == devices[-1] and k8s else queue
                if not tasks:
                    continue
                name, args = tasks.popleft()
                print(f"GPU {device} {name} pending={len(queue)+len(k8s)}", flush=True)
                with (root / (name+".log")).open("a") as log:
                    proc = subprocess.Popen([sys.executable, "-u", "-m", *args, "--url", url],
                                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=device),
                                            stdout=log, stderr=subprocess.STDOUT)
                running[device] = proc, name
                started[device] = time.monotonic()
            if running:
                time.sleep(3)
    finally:
        for proc, _ in running.values():
            proc.terminate()
        for proc, _ in running.values():
            proc.wait()
    return failures


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--experiment", type=str.lower, choices=["a", "b", "all"],
                    help="Default: B for pilot, A+B for the final full run")
    ap.add_argument("--devices", default=os.getenv("CUDA_VISIBLE_DEVICES") or "0,1,2,3")
    ap.add_argument("--context", help="Explicit Kubernetes test context for live trajectories")
    ap.add_argument("--url", help="Existing teacher chat/completions URL")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--legacy-method", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    experiment = args.experiment or ("b" if args.mode == "pilot" else "all")
    include_a, include_b = experiment != "b", experiment != "a"
    if include_a and args.mode != "full":
        ap.error("Experiment A is full-only. Use --mode full for the final run.")
    if args.legacy_method:
        if experiment != "a":
            ap.error("Legacy workers are only for A full")
        return legacy(args.legacy_method, args.url, legacy_root())
    cfg = config(args.mode) if include_b else None
    root = run_root(cfg) if include_b else legacy_root()
    devices = [s.strip() for s in args.devices.split(",")]
    if len(devices) != 4 or len(set(devices)) != 4 or not all(d.isdigit() for d in devices):
        ap.error("Expected four distinct CUDA indices, e.g. --devices 0,1,2,3")
    plan = dict(root=str(root), experiment=experiment, mode=args.mode, teacher=devices[0],
                workers=devices[1:], legacy=0, cpu=0, gpu=0, k8s=0)
    if include_a:
        from scripts.methods import FULL_METHODS
        plan.update(legacy=len(FULL_METHODS), legacy_root=str(legacy_root()))
    if include_b:
        plan.update(cpu=len(list(jobs(cfg, "cpu"))), gpu=len(list(jobs(cfg, "gpu"))),
                    k8s=len(list(jobs(cfg, "k8s"))) if args.context else "pending --context",
                    wave_ids=cfg["wave_ids"], ticks_per_trajectory=cfg["waves"]*cfg["steps_per_wave"])
        if cfg.get("paper"):
            from v17.selfcheck import METHODS, TRAIN_SEED, PROBE_SEED, ROUNDS
            plan["selfcheck"] = dict(methods=METHODS, rounds=ROUNDS, source="synthetic",
                                     train_seed=TRAIN_SEED, validation_seed=PROBE_SEED)
    print(json.dumps(plan, indent=2), flush=True)
    if args.plan:
        return
    root.mkdir(parents=True, exist_ok=True)
    save(root / "plan.json", plan)
    queue, live = deque(), deque()
    if include_b:
        subprocess.run([sys.executable, "-m", "v17.suite", "cpu", "--mode", args.mode], check=True)
        queue.extend(pending(cfg, "gpu", root))
        if args.context:
            live.extend(pending(cfg, "k8s", root, args.context))
            if live and not shutil.which("kubectl"):
                raise RuntimeError("kubectl required for --context")
    needs_anchors = any(name.startswith(("gpu_ours_", "gpu_cloud31b_action_distill_",
                                         "k8s_ours_", "k8s_cloud31b_action_distill_"))
                        for name, _ in (*queue, *live))
    old = legacy_jobs(legacy_root()) if include_a else []
    for i, item in enumerate(old):
        queue.insert(min(len(queue), 2+4*i), item)
    failed = []
    if queue or live:
        info = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,uuid,memory.total",
                                        "--format=csv,noheader"], text=True)
        if not set(devices) <= {line.split(",")[0].strip() for line in info.splitlines()}:
            raise RuntimeError("GPU indices unavailable")
        (root/"gpus.txt").write_text(info)
        if old:
            subprocess.run([sys.executable, "-m", "scripts.01_prepare_datasets", "--mode", "full", "--v17-a"], check=True)
        if needs_anchors:
            retention_prompts(root, args.mode)
        with (nullcontext(args.url) if args.url else teacher(devices[0], root)) as url:
            if cfg and cfg.get("paper"):
                from scripts.paper_b import snapshot
                from v17.selfcheck import calibrate
                retention_prompts(root, args.mode)
                calibrate(root, cfg, devices[1:], url, schedule)
                snapshot(root,cfg)
                failed = schedule(root, devices[1:], url, queue, live,
                                  lambda name: snapshot(root, cfg, name))
                snapshot(root, cfg)
            else:
                failed = schedule(root, devices[1:], url, queue, live)
        save(root / "failed.json", failed)
    if include_b:
        from scripts.report_v17 import summarize_run
        summary = summarize_run(root, cfg, root)
        print(json.dumps(summary, indent=2), flush=True)
        expected = ("cpu", "gpu", "k8s") if args.context else ("cpu", "gpu")
        if any(summary[g]["complete"] < plan[g] for g in expected):
            failed.append("incomplete B trajectories")
    if include_a and legacy_jobs(legacy_root()):
        failed.append("incomplete A methods")
    if failed:
        raise SystemExit(f"Incomplete {failed}. See {root}, rerun to resume.")
    print("Completed scheduled groups in", root)
    if include_b and not args.context and summary["k8s"]["complete"] < summary["k8s"]["planned"]:
        print("K8s is pending a test --context.")


if __name__ == "__main__":
    main()
