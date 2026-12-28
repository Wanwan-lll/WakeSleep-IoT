"""Run an offline benchmark, generate cases or compare CPU policies."""
import argparse
import json
from pathlib import Path

from .cases import export
from .evaluation import counts, evaluate
from .replay import LINKS, POLICIES, replay, summarize


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for task, help_text in (("generate", "Export three-domain scenario files"),
                            ("evaluate", "Evaluate the single-node guardrail"),
                            ("mec", "Replay five controllers on the same MEC schedule")):
        p = commands.add_parser(task, help=help_text)
        p.add_argument("--seed", type=int, default=2026)
        p.add_argument("--output", type=Path, help="Write local JSON or JSONL reports")
        if task == "mec":
            p.add_argument("--link", choices=LINKS, default="recovery")
            p.add_argument("--mode", choices=("pilot", "full"), default="pilot")
            p.add_argument("--trace", type=Path, help="Processed Alibaba trace from wakesleep.trace")
    args = parser.parse_args()
    if args.command == "generate":
        export(args.output or Path("outputs/cases"), args.seed)
        return
    if args.command == "evaluate":
        rows = evaluate(seed=args.seed)
        print("Single-node guardrail | raw verification")
        print(f"{'Domain':<25} {'Split':<10} {'Pass / cases':>12} {'Rate':>8}")
        for item in counts(rows):
            n, k = item["cases"], item["passed"]
            print(f"{item['domain']:<25} {item['split']:<10} {k:>6} / {n:>3} {k/n:>8.1%}")
        if args.output:
            write_rows(args.output / "guardrail.jsonl", rows)
        return
    if args.trace and not args.trace.is_file():
        parser.error("Missing --trace file. Run python -m wakesleep.trace --input data_raw first.")
    source = "alibaba" if args.trace else "synthetic"
    print(f"MEC | {source} | {args.mode} | {args.link} | seed {args.seed}")
    print(f"{'Controller':<22} {'Steps':>5} {'SLA (s)':>8} {'Replica-s':>11} {'Changes':>8} {'Timeouts':>9}")
    summaries = []
    for method in POLICIES:
        rows = list(replay(method, args.link, args.mode, args.seed, args.trace))
        stats = summarize(rows)
        summaries.append(dict(method=method, mode=args.mode, link=args.link, seed=args.seed,
                              source=source, **stats))
        print(f"{method:<22} {stats['steps']:>5} {stats['sla_s']:>8} {stats['replica_s']:>11}"
              f" {stats['changes']:>8} {stats['timeouts']:>9}")
        if args.output:
            write_rows(args.output / f"{method}.jsonl", rows)
    if args.output:
        (args.output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
