"""Validate complete 20-wave A reports and export method and wave counts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from common.env_resolver import load_a_config
from scripts.methods import FULL_METHODS
from v17.launch import legacy_root


def count(rate, size):
    n = round(rate * size)
    if not (0 <= n <= size and abs(n / size - rate) < 0.00015):
        raise ValueError(f"Rate {rate} cannot represent a pass count out of {size}")
    return n


def collect(folder):
    cfg = load_a_config()
    domains = cfg["domains"]
    methods, waves = [], []
    for key in FULL_METHODS:
        path = folder / f"{key}.json"
        raw = path.read_bytes()
        report = json.loads(raw)
        if report["method_key"] != key or report["schema_version"] != cfg["schema_version"]:
            raise ValueError(f"Method or schema mismatch in {path}")
        records, summary = report["wave_history"], report["summary"]
        if [r["wave"] for r in records] != list(range(1, 21)):
            raise ValueError(f"Expected waves 1 to 20 in {path}")
        total = 0
        for r in records:
            passed = count(r["avg_pass"], 27)
            by_domain = {d: count(r["domain_pass"][d], 9) for d in domains}
            by_hop = {f"hop{i}": count(r[f"hop{i}"], 9) for i in (1, 2, 3)}
            if not sum(by_domain.values()) == passed == sum(by_hop.values()):
                raise ValueError(f"Inconsistent counts in {path}, wave {r['wave']}")
            total += passed
            waves.append(dict(method=key, wave=r["wave"], passed_27=passed, **by_domain, **by_hop))
        rewired = {f"rewired_{d}": count(summary[f"rewired_{d}"], 40) for d in domains}
        rw = sum(rewired.values())
        if total != count(summary["avg_domain_pass"], 540) or rw != count(summary["rewired_pass"], 120):
            raise ValueError(f"Summary disagrees with per-domain counts in {path}")
        methods.append(dict(method=key, passed_540=total, rewired_120=rw, **rewired,
                            projection_rate=summary["projection_rate"],
                            sha256=hashlib.sha256(raw).hexdigest()))
    return methods, waves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=legacy_root() / "legacy")
    parser.add_argument("--output", type=Path, default=Path("results/a"))
    args = parser.parse_args()
    methods, waves = collect(args.input)
    args.output.mkdir(exist_ok=True, parents=True)
    for name, rows in [("methods", methods), ("waves", waves)]:
        with (args.output / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Verified {len(methods)} methods and {len(waves)} wave reports in {args.input}")


if __name__ == "__main__":
    main()
