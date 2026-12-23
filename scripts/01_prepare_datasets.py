#!/usr/bin/env python3
"""Prepare and validate multi-domain IoT evolution streams + public benchmarks under Hard Validation Gate."""

from __future__ import annotations

import argparse

from common.env_resolver import RESULTS_DIR, load_a_config, load_config, resolve_model_path
from iot_domains.benchmark_loader import prepare_all_benchmarks
from scripts.verify_domain_feasibility import verify_mode_feasibility


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare wakesleep IoT-J benchmarks and verify local model paths.")
    parser.add_argument("--mode", choices=["smoke", "pilot", "full", "all"], default="all")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--download-missing", action="store_true")
    parser.add_argument("--offline-smoke-synth", action="store_true")
    parser.add_argument("--v17-a", action="store_true")
    args = parser.parse_args()

    cfg = load_a_config() if args.v17_a else load_config()
    for key in ("teacher", "qwen3_8b", "qwen3_4b"):
        resolved = resolve_model_path(key, cfg=cfg, allow_download=args.download_missing, allow_missing=True)
        print(f"[data] Model {key} -> {resolved}")

    modes = ["smoke", "pilot", "full"] if args.mode == "all" else [args.mode]
    lines = ["# WakeSleep IoT-J Dataset Preparation Report", ""]
    for m in modes:
        use_synth = bool(args.offline_smoke_synth and m == "smoke")
        manifest = prepare_all_benchmarks(cfg, mode=m, force=args.force, allow_offline_smoke_synth=use_synth)
        verify_mode_feasibility(cfg, m, allow_smoke_synth=use_synth)
        print(f"[data] Prepared & verified mode='{m}': {manifest}")
        lines.extend([f"## Mode: `{m}`", ""])
        for k, v in manifest.items():
            lines.append(f"- **{k}**: `{v}`")
        lines.append("")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "data_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
