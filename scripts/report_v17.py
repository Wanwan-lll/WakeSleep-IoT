"""Aggregate paired runs. Keep trace, execution type, link, and method separate."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from v17.stream import config, run_root, save
from v17.suite import jobs, path, report


def analyze(root, cfg, group, folder):
    folder.mkdir(parents=True, exist_ok=True)
    n = report(root, cfg, group, folder / f"{group}.csv")
    if n != len(list(jobs(cfg, group))):
        raise ValueError(f"{group} incomplete, only {n} trajectories")
    profiles = defaultdict(list)
    metrics = defaultdict(list)
    for job in jobs(cfg, group):
        method, source, seed, link = job
        p = path(root, group, job)
        overall = json.loads((p / "summary.json").read_bytes())
        steps = [json.loads(line) for line in (p / "steps.jsonl").read_bytes().splitlines()]
        expected = [w for w in cfg["wave_ids"] for _ in range(cfg["steps_per_wave"])]
        if ([r["t"] for r in steps] != list(range(len(expected)))
                or [r["wave"] for r in steps] != expected or overall["mode"] != cfg["mode"]):
            raise ValueError(f"Incorrect mode or step schedule in {p}")
        metrics[(source, link, method)].append(overall)
        for r in steps:
            profiles[(source, seed, link, method)].append(r)
    if group != "k8s":
        for (source, seed, link, method), rows in profiles.items():
            reference = profiles[(source, seed, link, cfg[group][0])]
            fields = ("phase", "topology", "rps", "online")
            if any(x[k] != y[k] for x, y in zip(rows, reference) for k in fields):
                raise ValueError(f"Exogenous schedule mismatch in {method}/{source}/{seed}/{link}")
    columns = ["sla_s", "service_sla_s", "incidents", "censored", "replica_s", "changes",
               "scale_reversals", "timeouts", "virtual_control_p95_ms", "backlog_peak", "backlog_end",
               "sleep_count", "http_tx", "http_rx", "train_s", "train_wh", "update_bytes", "rollback_s"]
    with (folder / f"{group}_paired.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["mode", "source", "link", "method", "seeds"] + ["mean_"+x for x in columns])
        for key, values in sorted(metrics.items()):
            writer.writerow([cfg["mode"], *key, len(values)] + [
                round(mean(r[col] for r in values), 4) if all(r.get(col) is not None for r in values) else ""
                for col in columns])
    print(f"{n} complete trajectories, {sum(map(len, profiles.values()))} decisions")
    if group == "cpu":
        plot(folder, profiles, cfg)
    return [r for values in metrics.values() for r in values]


def summarize_run(root, cfg, folder):
    """Summarize the whole B run, with missing hardware groups left visibly pending."""
    summary = dict(mode=cfg["mode"], wave_ids=cfg["wave_ids"], steps_per_wave=cfg["steps_per_wave"])
    for group in ("cpu", "gpu", "k8s"):
        files = [path(root, group, job) / "summary.json" for job in jobs(cfg, group)]
        done = [p for p in files if p.exists()]
        stats = dict(complete=len(done), planned=len(files))
        summary[group] = stats
        if len(files) == len(done):
            rows = analyze(root, cfg, group, folder)
        else:
            rows = [json.loads(p.read_bytes()) for p in done]
        if not rows:
            continue
        stats["decisions"] = sum(r["steps"] for r in rows)
        if group == "cpu":
            continue
        learning = [r for r in rows if "updates_used" in r]
        recovery = [r for r in learning if r["link"] == "recovery"]
        drills = [r for r in rows if r["rollback_ok"] is not None]
        stats.update(offline_http_bytes=sum(r.get("offline_http_bytes", 0) for r in rows),
                     rpc_errors=sum(r["rpc_error"] for r in rows),
                     learning_runs=len(learning), used_update_runs=sum(r["updates_used"] > 0 for r in learning),
                     recovery_learning_runs=len(recovery),
                     used_offline_experience_after_reconnect=sum(r["reconnected_update_used"] for r in recovery),
                     rollback_drills=len(drills), successful_rollbacks=sum(r["rollback_ok"] for r in drills))
        if group == "k8s":
            stats.update(requests=sum(r["http_requests"] for r in rows),
                         failovers=sum(r["failovers"] for r in rows),
                         scale_errors=sum(r["scale_errors"] for r in rows))
    save(folder / "overview.json", summary)
    return summary


def plot(folder, profiles, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True)
    fig.subplots_adjust(left=.11, right=.96, bottom=.115, top=.78, hspace=.18)
    colors = ["#087E83", "#B84E29", "#40578D"]
    lines = [("reactive", "recovery", "Local feedback"), ("remote_rule", "recovery", "Remote, reconnect W17"),
             ("remote_rule", "prolonged", "Remote, offline through W20")]
    width = cfg["steps_per_wave"] * cfg["step_s"] / 60
    start, end = cfg["links"]["recovery"]["offline"]
    def before(wave):
        return width * sum(w < wave for w in cfg["wave_ids"])
    left, right, fault = before(start), before(end+1), before(13)
    duration = cfg["waves"] * width
    for ax in (top, bottom):
        ax.axvspan(left, right, color="#F3E7D8", lw=0)
        ax.axvline(fault, color="#94775E", lw=1, ls=":")
        ax.grid(axis="y", color="#E4E9ED", lw=.8)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#C5CFD8")
        ax.tick_params(colors="#3C5465", length=0, pad=6)
    for (method, link, label), color, style in zip(lines, colors, ["-", "-", "--"]):
        trials = [profiles[("alibaba", s, link, method)] for s in cfg["seeds"]]
        x = np.arange(1, len(trials[0])+1)*cfg["step_s"]/60
        sla = np.array([[bool(r["sla_services"]) for r in trial] for trial in trials]).cumsum(axis=1)
        reps = np.array([[sum(r["replicas"]) for r in trial] for trial in trials])
        top.plot(x, sla.mean(axis=0)*cfg["step_s"], label=label, c=color, lw=2.1, ls=style)
        bottom.plot(x, reps.mean(axis=0), c=color, lw=2.1, ls=style)
    top.set_ylabel("Cumulative SLA breach (s)", fontsize=10)
    bottom.set_ylabel("Active replicas")
    bottom.set_xlabel("Sampled wave (one minute per wave)" if cfg["mode"] == "pilot" else "Simulated time (min)")
    top.set_xlim(0, duration)
    top.set_ylim(bottom=0)
    if cfg["mode"] == "pilot":
        bottom.set_xticks([(i+.5)*width for i in range(cfg["waves"])], [f"W{w}" for w in cfg["wave_ids"]])
    else:
        bottom.set_xticks(np.linspace(0, duration, 11))
    top.text(left+.01*duration, .85, "Cloud offline", transform=top.get_xaxis_transform(), color="#76583D", fontsize=9)
    top.text(fault+.01*duration, .85, "Route failure", transform=top.get_xaxis_transform(), color="#76583D", fontsize=9)
    fig.text(.11, .94, "MEC feedback control during a cloud outage", fontsize=16, weight="bold", color="#183747")
    subtitle = "Pilot   /   One seed, six sampled waves" if cfg["mode"] == "pilot" else "Full   /   Mean of three paired seeds"
    fig.text(.11, .895, f"{subtitle}   /   Alibaba trace-driven simulation",
             fontsize=10, color="#3C5465")
    fig.legend(loc="upper left", bbox_to_anchor=(.1, .875), ncol=3, frameon=False, fontsize=9)
    fig.savefig(folder/"cpu_recovery.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=["cpu", "gpu", "k8s", "all"], nargs="?", default="all")
    ap.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    cfg = config(args.mode)
    folder = args.output or Path("results/v17") / args.mode
    if args.group == "all":
        print(json.dumps(summarize_run(run_root(cfg), cfg, folder), indent=2))
    else:
        analyze(run_root(cfg), cfg, args.group, folder)
