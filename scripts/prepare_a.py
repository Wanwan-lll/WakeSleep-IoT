"""Rebuild and verify the disjoint A benchmark from local upstream data files."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from common.env_resolver import get_datasets_dir, load_a_config
from iot_domains import benchmark_loader as loader
from scripts.verify_domain_feasibility import verify_mode_feasibility


RAW = {
    "TIGER-Lab/MMLU-Pro": ("test.parquet", "test", "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"),
    "prnshv/ORANBench": ("oran.parquet", "train", "1dafd3e4606c9e08add68797cdb0f202679dca4e4f6136c99a30bd1939f62778"),
    "google/IFEval": ("ifeval.jsonl", "train", "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2"),
}


def public_data(folder, name, **kwargs):
    import duckdb
    filename, split, sha = RAW[name]
    path = folder / filename
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Unexpected source: {path}")
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
    else:
        cur = duckdb.execute("SELECT * EXCLUDE(file_row_number) FROM read_parquet(?, "
                             "file_row_number=true) ORDER BY file_row_number", [str(path)])
        keys = [x[0] for x in cur.description]
        rows = [dict(zip(keys, r)) for r in cur.fetchall()]
    return {split: rows}


def prepare(cfg, raw):
    with patch.object(loader, "_load_dataset_retry", lambda name, **kw: public_data(raw, name, **kw)), \
         patch.object(loader, "_fetch_oranbench_github", side_effect=RuntimeError("Offline build")):
        meta = loader.prepare_all_benchmarks(cfg, "full", force=True)
    for key, spec in (("oranbench", "oranbench"), ("iot_rca", "rca_audit"),
                      ("mmlu", "mmlu"), ("ifeval", "ifeval")):
        if meta[key + "_total"] != cfg["modes"]["full"][spec + "_size"]:
            raise ValueError(meta)
    folder = get_datasets_dir(cfg, "full")
    changes = meta["resampled_eval_ids"]
    meta.update(raw_sha256={name: spec[2] for name, spec in RAW.items()})
    loader._save_json(folder / "manifest.json", meta)
    print({key:len(v) for key,v in changes.items()}, "resampled")
    verify_mode_feasibility(cfg, "full")
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="Directory containing test.parquet, oran.parquet and ifeval.jsonl")
    args = parser.parse_args()
    for _, (filename, _, sha) in RAW.items():
        path = args.raw / filename
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            parser.error(f"Expected {filename} with SHA-256 {sha}. See docs/reproduction.md")
    print("Verified", prepare(load_a_config(), args.raw))
