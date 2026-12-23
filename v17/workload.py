"""Mounted in the test namespace. Standard library only."""
import asyncio
import http.client
import json
import math
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DATA = Path("/tmp")
HOSTS = [f"mec-{i}" for i in range(8)]
SLOT = threading.Semaphore(1)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        code, fallback = 200, 0
        if self.path == "/blocked":
            code = 503
        elif self.path != "/ready":
            with SLOT:
                time.sleep(float(os.environ.get("REQUEST_MS", "25")) / 1000)
            # Real second-hop calls. A selected edge returns 503 during the fault phase.
            if self.path.startswith("/call/"):
                dest, backup, fault = map(int, self.path.split("/")[2:])
                code = 503
                for host, path in ((dest, "/blocked" if fault else "/work"), (backup, "/work")):
                    if not (0 <= host < 8):
                        break
                    conn = http.client.HTTPConnection(HOSTS[host], 8080, timeout=.8)
                    try:
                        conn.request("GET", path)
                        resp = conn.getresponse()
                        code = resp.status
                        resp.read()
                    except (OSError, http.client.HTTPException):
                        code = 503
                    finally:
                        conn.close()
                    if code == 200:
                        break
                    fallback = 1
        try:
            self.send_response(code)
            self.send_header("Content-Length", "1")
            self.end_headers()
            self.wfile.write(str(fallback).encode())
        except OSError:
            pass

    def log_message(self, *args):
        pass


async def invoke(host, path, delay, timeout, port=8080):
    await asyncio.sleep(delay)
    t = time.monotonic()
    writer = None
    ok = fallback = 0
    try:
        async with asyncio.timeout(timeout):
            reader, writer = await asyncio.open_connection(host, port)
            writer.write(f"GET {path} HTTP/1.0\r\nHost: {host}\r\n\r\n".encode())
            await writer.drain()
            header = await reader.readuntil(b"\r\n\r\n")
            body = await reader.readexactly(1)
            ok = int(header.split()[1] == b"200")
            fallback = int(body == b"1")
    except (OSError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
        pass
    finally:
        if writer:
            writer.close()
    return (time.monotonic() - t)*1000, 1-ok, fallback


async def load_round(spec):
    started = time.monotonic()
    jobs = []
    a, b, c, d, broken = spec["route"]
    for i, rate in enumerate(spec["rates"]):
        n = max(1, round(rate))
        for j in range(n):
            path = "/work"
            if i == a and j % 10 == 0:
                path = f"/call/{b}/{d}/{broken}"
            elif i == c and broken and j % 10 == 0:
                path = f"/call/{d}/{d}/0"
            jobs.append(invoke(HOSTS[i], path, j/n, spec["timeout"]))
    values = await asyncio.gather(*jobs)
    elapsed = time.monotonic() - started
    stats = []
    for rate in spec["rates"]:
        n = max(1, round(rate))
        batch, values = values[:n], values[n:]
        stats.append(dict(count=n, p99_ms=round(sorted(x[0] for x in batch)[math.ceil(.99*n)-1], 2),
                          errors=sum(x[1] for x in batch), failovers=sum(x[2] for x in batch)))
    return dict(seq=spec["seq"], services=stats, elapsed=elapsed)


async def drive():
    config = DATA / "plan"
    while True:
        if not config.exists():
            await asyncio.sleep(.1)
            continue
        spec = json.loads(config.read_bytes())
        result = await load_round(spec)
        with (DATA / "history").open("a") as f:
            f.write(json.dumps(result) + "\n")


def command():
    # The driver keeps running during scaling, model training and controller stalls.
    spec = json.load(sys.stdin)
    tmp = DATA / "plan.tmp"
    tmp.write_text(json.dumps(spec))
    tmp.replace(DATA / "plan")
    since = spec["since"]
    history = DATA / "history"
    deadline = time.monotonic()+30
    while time.monotonic() < deadline:
        if history.exists():
            with history.open("rb") as f:
                f.seek(since)
                lines = f.readlines()
                if lines and lines[-1].endswith(b"\n"):
                    rounds = [json.loads(line) for line in lines]
                    if rounds[-1]["seq"] == spec["seq"]:
                        print(json.dumps(dict(offset=f.tell(), rounds=rounds)))
                        return
        time.sleep(.1)
    raise TimeoutError("No load samples")


if __name__ == "__main__":
    role = sys.argv[1]
    if role == "serve":
        ThreadingHTTPServer.request_queue_size = 256
        ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
    elif role == "drive":
        asyncio.run(drive())
    elif role == "command":
        command()
