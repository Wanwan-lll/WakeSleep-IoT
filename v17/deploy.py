"""A measured update drill on one host. Transport is TCP loopback, not WAN."""
import hashlib
import socket
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from core.nullspace_consolidator import TARGET_PROJ_NAMES, get_decoder_layers


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def transfer(source, destination):
    with socket.socket() as server, ThreadPoolExecutor(1) as pool:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        server.settimeout(120)

        def receive():
            conn, _ = server.accept()
            with conn, destination.open("wb") as f:
                conn.settimeout(120)
                while True:
                    chunk = conn.recv(2**20)
                    if not chunk:
                        return f.tell()
                    f.write(chunk)

        reader = pool.submit(receive)
        with socket.create_connection(server.getsockname(), timeout=120) as client, source.open("rb") as f:
            sent = client.sendfile(f)
        received = reader.result()
    if sent != received or received != source.stat().st_size:
        raise IOError("Incomplete checkpoint")
    return received


def mutable_state(wrapper, start, end):
    """Snapshot every trainable or folded tensor, excluding the unchanged base."""
    state = {}
    for i, layer in enumerate(get_decoder_layers(wrapper.model)):
        if start <= i <= end:
            for name, module in layer.named_modules():
                if name.split(".")[-1] in TARGET_PROJ_NAMES:
                    state[f"{i}.{name}"] = module.weight.detach()
        for name, param in layer.named_parameters():
            if name.endswith(("lora_A", "lora_B")):
                state[f"{i}.{name}"] = param.detach()
    if wrapper.graph_prefix is not None:
        state.update({"graph." + k: v for k, v in wrapper.graph_prefix.state_dict().items()})
    if not state:
        raise RuntimeError("No updated weights found")
    return state


@torch.no_grad()
def restore(state, path, check=False):
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if data.keys() != state.keys():
        raise ValueError("Mismatched update keys")
    for k, tensor in state.items():
        if data[k].shape != tensor.shape or data[k].dtype != tensor.dtype:
            raise ValueError(f"Shape or dtype mismatch for {k}")
        tensor.copy_(data[k])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    if check:
        return all(torch.equal(t.cpu(), data[k]) for k, t in state.items())
    return True


@torch.no_grad()
def drill(state, previous, folder):
    """Interrupt an activation, recover prior tensors, then activate the valid update."""
    begin = time.perf_counter()
    candidate, received = folder / "candidate.pt", folder / "received.pt"
    torch.save(state, candidate)
    expected = digest(candidate)
    then = time.perf_counter()
    size = transfer(candidate, received)
    tx_s = time.perf_counter() - then
    if digest(received) != expected:
        restore(state, previous)
        raise IOError("Bad checkpoint checksum")
    next(iter(state.values())).zero_()  # inject a partial write failure
    then = time.perf_counter()
    ok = restore(state, previous, check=True)
    rollback_s = time.perf_counter() - then
    if not ok:
        raise RuntimeError("Rollback failed")
    then = time.perf_counter()
    try:
        restore(state, received)
    except Exception:
        restore(state, previous, check=True)
        raise
    return dict(transport="tcp_loopback", bytes_received=size, transfer_s=tx_s,
                rollback_s=rollback_s, rollback_success=ok, switch_block_s=time.perf_counter()-then,
                drill_s=time.perf_counter()-begin, sha256=expected)


def update(engine, ready, wave, measure):
    if not measure:
        return engine.train(ready, wave)
    with tempfile.TemporaryDirectory(dir=engine.folder) as temp:
        folder = Path(temp)
        before = folder / "before.pt"
        state = mutable_state(engine.wrapper, engine.start, engine.end)
        torch.save(state, before)
        result = engine.train(ready, wave)
        result["activation"] = drill(state, before, folder)
        return result
