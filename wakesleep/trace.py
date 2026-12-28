"""Build the 40-minute replay without using future variability to select services."""
import argparse
import hashlib
import json
import statistics
import tarfile
from collections import defaultdict
from pathlib import Path


EXPECTED_SHA256 = {
    "MSRTQps_0.tar.gz": "8feb324ba06a1abaa1639a031720023d7bbbcfc3de75cfc46194455ad2d80a1d",
    "MSRTQps_1.tar.gz": "0636435aaa259caeb78eea1dc25ecdfd3210221b6cfaf4256743f056cfc14b77",
}


def build(root):
    data = defaultdict(dict)
    sources = {}
    for shard in (0, 1):
        path = root / f"MSRTQps_{shard}.tar.gz"
        with path.open("rb") as f:
            sha = hashlib.sha256()
            for buf in iter(lambda: f.read(2**20), b""):
                sha.update(buf)
            sources[path.name] = sha.hexdigest()
        if sources[path.name] != EXPECTED_SHA256[path.name]:
            raise ValueError(f"Checksum mismatch for {path.name}. See docs/reproduction.md")
        with tarfile.open(path, "r|gz") as tf:
            for member in tf:
                if not member.isfile() or not member.name.endswith(".csv"):
                    continue
                raw = tf.extractfile(member)
                print(member.name, raw.readline(), flush=True)
                for row in raw:
                    if b",providerRPC_MCR," not in row:
                        continue
                    _, ts, service, _, _, v = row.rstrip().split(b",")
                    t = int(ts) // 60000
                    if 0 <= t < 60:
                        d = data[service]
                        d[t] = d.get(t, 0.) + float(v)
    eligible = []
    for name, d in data.items():
        c = [d[i] for i in range(20) if i in d]
        if len(c) == 20 and statistics.mean(c) >= 1.0:
            mean = statistics.mean(c)
            eligible.append((statistics.pstdev(c) / mean, name, mean))
    eligible.sort()
    if len(eligible) < 8:
        raise ValueError(f"Only {len(eligible)} eligible services")
    services = []
    for i in range(8):
        cv, name, mean = eligible[int(len(eligible) * (i + 0.5) / 8)]
        d = data[name]
        last = d[19]
        ratio = []
        for t in range(20, 60):
            last = d.get(t, last)
            ratio.append(round(last / mean, 6))
        services.append(dict(service=name.decode(), cv=round(cv, 6),
                             calibration_mean=round(mean, 6), relative_rate=ratio,
                             imputed_minutes=[t for t in range(20, 60) if t not in d]))
    return dict(source="alibaba/clusterdata/cluster-trace-microservices-v2021",
                metric="providerRPC_MCR", sha256=sources, eligible=len(eligible), services=services)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data_raw"))
    parser.add_argument("--output", type=Path, default=Path("data_raw/mec_trace.json"))
    args = parser.parse_args()
    result = build(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(args.output, result["eligible"])
