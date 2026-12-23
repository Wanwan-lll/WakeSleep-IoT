"""GPU energy, latency percentiles, pure-NumPy AUROC/F1, and GPU Gram spectral weight drift."""

from __future__ import annotations

import math
import os
import subprocess
import threading
import time
from typing import Any, Sequence

import numpy as np
import torch


class LatencyTracker:
    """Collect per-request latencies (ms) and compute summary statistics."""

    def __init__(self) -> None:
        self.samples_ms: list[float] = []

    def add(self, ms: float) -> None:
        self.samples_ms.append(float(ms))

    def extend(self, values_ms: list[float]) -> None:
        self.samples_ms.extend(float(v) for v in values_ms)

    def summary(self) -> dict[str, float]:
        if not self.samples_ms:
            return {"mean_ms": 0.0, "p50_ms": 0.0, "p99_ms": 0.0, "count": 0}
        arr = np.asarray(self.samples_ms, dtype=np.float64)
        return {
            "mean_ms": round(float(np.mean(arr)), 2),
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p99_ms": round(float(np.percentile(arr, 99)), 2),
            "count": int(arr.size),
        }


def _resolve_physical_gpu_index() -> int:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not vis:
        return 0
    first = vis.split(",")[0].strip()
    try:
        return int(first)
    except ValueError:
        return 0


class GPUEnergyProfiler:
    """Context manager sampling GPU power draw (pynvml/nvidia-smi) and peak VRAM."""

    def __init__(self, sample_interval_s: float = 0.25) -> None:
        self.sample_interval_s = sample_interval_s
        self.duration_sec: float = 0.0
        self.energy_wh: float = 0.0
        self.mean_power_w: float = 0.0
        self.peak_vram_gb: float = 0.0
        self._stop_event = threading.Event()
        self._power_samples_w: list[float] = []
        self._thread: threading.Thread | None = None
        self._start_t: float = 0.0

    def _read_power_nvml(self, handle: Any, pynvml_mod: Any) -> float | None:
        try:
            mw = pynvml_mod.nvmlDeviceGetPowerUsage(handle)
            return float(mw) / 1000.0
        except Exception:  # noqa: BLE001
            return None

    def _read_power_smi(self, gpu_idx: int) -> float | None:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={gpu_idx}",
                    "--query-gpu=power.draw",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=2,
            ).strip()
            return float(out.splitlines()[0].strip())
        except Exception:  # noqa: BLE001
            return None

    def _poll_loop(self) -> None:
        gpu_idx = _resolve_physical_gpu_index()
        pynvml_mod = None
        nvml_handle = None
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_idx)
            pynvml_mod = pynvml
        except Exception:  # noqa: BLE001
            pynvml_mod = None

        while not self._stop_event.is_set():
            pw = None
            if pynvml_mod is not None and nvml_handle is not None:
                pw = self._read_power_nvml(nvml_handle, pynvml_mod)
            if pw is None:
                pw = self._read_power_smi(gpu_idx)
            if pw is not None and pw > 0:
                self._power_samples_w.append(pw)
            self._stop_event.wait(self.sample_interval_s)

        if pynvml_mod is not None:
            try:
                pynvml_mod.nvmlShutdown()
            except Exception:  # noqa: BLE001
                pass

    def __enter__(self) -> "GPUEnergyProfiler":
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self._start_t = time.perf_counter()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            self.peak_vram_gb = round(float(torch.cuda.max_memory_allocated()) / (1024**3), 2)
        self.duration_sec = round(max(0.0, time.perf_counter() - self._start_t), 2)
        if self._power_samples_w:
            self.mean_power_w = round(float(np.mean(self._power_samples_w)), 2)
            self.energy_wh = round(self.mean_power_w * (self.duration_sec / 3600.0), 4)


def compute_binary_auroc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Exact tie-aware Mann-Whitney U AUROC implemented purely in NumPy (no sklearn)."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    if yt.size == 0 or ys.size != yt.size:
        return 0.5
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(ys, kind="mergesort")
    sorted_scores = ys[order]
    ranks = np.empty_like(sorted_scores, dtype=np.float64)

    i = 0
    n = sorted_scores.size
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[i:j] = avg_rank
        i = j

    inv_ranks = np.empty_like(ranks)
    inv_ranks[order] = ranks
    sum_pos_ranks = float(np.sum(inv_ranks[yt == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return round(float(max(0.0, min(1.0, auc))), 4)


def compute_multilabel_f1(pred_sets: Sequence[set[int]], true_sets: Sequence[set[int]]) -> float:
    """Micro-averaged node-set F1 across scenarios."""
    tp = fp = fn = 0
    for pred, gold in zip(pred_sets, true_sets):
        tp += len(pred & gold)
        fp += len(pred - gold)
        fn += len(gold - pred)
    if tp == 0:
        return 0.0 if (fp > 0 or fn > 0) else 1.0
    prec = tp / float(tp + fp)
    rec = tp / float(tp + fn)
    return round(float(2.0 * prec * rec / max(1e-12, prec + rec)), 4)


def _iter_model_layers(model: Any) -> list[Any]:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        inner = model.base_model.model
        if hasattr(inner, "model") and hasattr(inner.model, "layers"):
            return list(inner.model.layers)
    return []


def snapshot_layer_weights(model: Any, layer_indices: list[int]) -> dict[str, torch.Tensor]:
    """Snapshot selected MLP down_proj & attention o_proj weights on CPU for drift computation."""
    snap: dict[str, torch.Tensor] = {}
    layers = _iter_model_layers(model)
    for idx in layer_indices:
        if 0 <= idx < len(layers):
            blk = layers[idx]
            for name, proj in (
                (f"l{idx}.o_proj", getattr(getattr(blk, "self_attn", None), "o_proj", None)),
                (f"l{idx}.down_proj", getattr(getattr(blk, "mlp", None), "down_proj", None)),
            ):
                if proj is not None and hasattr(proj, "effective_weight"):
                    snap[name] = proj.effective_weight().detach().float().cpu().clone()
                elif proj is not None and hasattr(proj, "weight"):
                    snap[name] = proj.weight.detach().float().cpu().clone()
    return snap


@torch.no_grad()
def compute_spectral_weight_drift(
    model: Any,
    ref_snap: dict[str, torch.Tensor],
    layer_indices: list[int],
) -> float:
    """Compute mean top singular value of weight deltas on GPU via small-dim Gram matrix."""
    if not ref_snap:
        return 0.0
    layers = _iter_model_layers(model)
    drifts: list[float] = []
    for idx in layer_indices:
        if not (0 <= idx < len(layers)):
            continue
        blk = layers[idx]
        for name, proj in (
            (f"l{idx}.o_proj", getattr(getattr(blk, "self_attn", None), "o_proj", None)),
            (f"l{idx}.down_proj", getattr(getattr(blk, "mlp", None), "down_proj", None)),
        ):
            if proj is None or name not in ref_snap:
                continue
            cur = proj.effective_weight().detach().float() if hasattr(proj, "effective_weight") else proj.weight.detach().float()
            ref = ref_snap[name].to(device=cur.device, dtype=torch.float32)
            diff = cur - ref
            if diff.shape[0] <= diff.shape[1]:
                gram = diff @ diff.T
            else:
                gram = diff.T @ diff
            eigvals = torch.linalg.eigvalsh(gram)
            top_sv = float(math.sqrt(max(0.0, float(eigvals.max().item()))))
            drifts.append(top_sv)
    if not drifts:
        return 0.0
    return round(float(np.mean(drifts)), 3)


def aggregate_per_domain_runs(
    per_domain_results: list[dict[str, Any]],
    display_name: str,
    method_key: str,
) -> dict[str, Any]:
    """Aggregate 3 independent per-domain runs [telecom_oran, edge_mec_k8s, industrial_microgrid]."""
    wave_map: dict[int, dict[str, Any]] = {}
    for res in per_domain_results:
        for wh in res.get("wave_history", []):
            w = int(wh["wave"])
            slot = wave_map.setdefault(
                w,
                {
                    "wave": w,
                    "domain_pass": {},
                    "avg_passes": [],
                    "h1s": [],
                    "h2s": [],
                    "h3s": [],
                    "stales": [],
                    "hw_safes": [],
                    "lats": [],
                    "rev_flags": [],
                    "online_flags": [],
                },
            )
            slot["domain_pass"].update(wh.get("domain_pass", {}))
            slot["avg_passes"].append(float(wh.get("avg_pass", 0.0)))
            slot["h1s"].append(float(wh.get("hop1", 0.0)))
            slot["h2s"].append(float(wh.get("hop2", 0.0)))
            slot["h3s"].append(float(wh.get("hop3", 0.0)))
            slot["lats"].append(float(wh.get("wake_p99_ms", 0.0)))
            slot["hw_safes"].append(float(wh.get("hw_safety_rate", 0.0)))
            slot["rev_flags"].append(bool(wh.get("is_reversal_wave", False)))
            slot["online_flags"].append(bool(wh.get("cloud_online", True)))
            if wh.get("is_reversal_wave"):
                slot["stales"].append(float(wh.get("stale_rate", 0.0)))

    merged_waves = []
    for w in sorted(wave_map):
        s = wave_map[w]
        merged_waves.append(
            {
                "wave": w,
                "cloud_online": all(s["online_flags"]) if s["online_flags"] else True,
                "is_reversal_wave": any(s["rev_flags"]),
                "domain_pass": s["domain_pass"],
                "avg_pass": round(float(np.mean(s["avg_passes"])), 4) if s["avg_passes"] else 0.0,
                "hop1": round(float(np.mean(s["h1s"])), 4) if s["h1s"] else 0.0,
                "hop2": round(float(np.mean(s["h2s"])), 4) if s["h2s"] else 0.0,
                "hop3": round(float(np.mean(s["h3s"])), 4) if s["h3s"] else 0.0,
                "stale_rate": round(float(np.mean(s["stales"])), 4) if s["stales"] else 0.0,
                "hw_safety_rate": round(float(np.mean(s["hw_safes"])), 4) if s["hw_safes"] else 0.0,
                "wake_p99_ms": round(float(np.mean(s["lats"])), 2) if s["lats"] else 0.0,
            }
        )

    def _avg_sum(k: str) -> float:
        return round(float(np.mean([float(r["summary"].get(k, 0.0)) for r in per_domain_results])), 4)

    r_oran = per_domain_results[0]["summary"] if len(per_domain_results) > 0 else {}
    r_mec = per_domain_results[1]["summary"] if len(per_domain_results) > 1 else {}
    r_grid = per_domain_results[2]["summary"] if len(per_domain_results) > 2 else {}

    merged_summary = {
        "telecom_oran_pass": float(r_oran.get("telecom_oran_pass", 0.0)),
        "edge_mec_k8s_pass": float(r_mec.get("edge_mec_k8s_pass", 0.0)),
        "industrial_microgrid_pass": float(r_grid.get("industrial_microgrid_pass", 0.0)),
        "avg_domain_pass": _avg_sum("avg_domain_pass"),
        "hop1_pass": _avg_sum("hop1_pass"),
        "hop2_pass": _avg_sum("hop2_pass"),
        "hop3_pass": _avg_sum("hop3_pass"),
        "hop23_pass": _avg_sum("hop23_pass"),
        "reversal_pass": _avg_sum("reversal_pass"),
        "stale_rate": _avg_sum("stale_rate"),
        "wake_p50_ms": round(float(np.mean([float(r["summary"].get("wake_p50_ms", 0.0)) for r in per_domain_results])), 2),
        "wake_p99_ms": round(float(np.mean([float(r["summary"].get("wake_p99_ms", 0.0)) for r in per_domain_results])), 2),
        "peak_vram_gb": round(float(max(float(r["summary"].get("peak_vram_gb", 0.0)) for r in per_domain_results)), 2),
        "rewired_telecom_oran": float(r_oran.get("rewired_telecom_oran", 0.0)),
        "rewired_edge_mec_k8s": float(r_mec.get("rewired_edge_mec_k8s", 0.0)),
        "rewired_industrial_microgrid": float(r_grid.get("rewired_industrial_microgrid", 0.0)),
        "rewired_pass": _avg_sum("rewired_pass"),
        "oranbench_acc": round(float(r_oran.get("oranbench_acc", 0.0)), 4),
        "iot_rca_acc": _avg_sum("iot_rca_acc"),
        "mmlu_pro_acc": _avg_sum("mmlu_pro_acc"),
        "ifeval_acc": _avg_sum("ifeval_acc"),
        "spectral_drift": round(float(np.mean([float(r["summary"].get("spectral_drift", 0.0)) for r in per_domain_results])), 3),
        "audit_root_f1": _avg_sum("audit_root_f1"),
        "audit_cascade_f1": _avg_sum("audit_cascade_f1"),
        "daytime_presleep_pass": _avg_sum("daytime_presleep_pass"),
        "online_zero_violation_rate": _avg_sum("online_zero_violation_rate"),
        "hw_safety_rate": _avg_sum("hw_safety_rate"),
        "projection_rate": _avg_sum("projection_rate"),
        "etc_trigger_rate": _avg_sum("etc_trigger_rate"),
        "cloud_sync_waves": int(r_oran.get("cloud_sync_waves", 0)),
        "offline_outage_pass": _avg_sum("offline_outage_pass"),
        "uplink_bw_saved_ratio": _avg_sum("uplink_bw_saved_ratio"),
        "twin_calls": sum(int(r["summary"].get("twin_calls", 0)) for r in per_domain_results),
        "sleep_budget_chains": sum(int(r["summary"].get("sleep_budget_chains", 0)) for r in per_domain_results),
        "energy_wh": round(sum(float(r["summary"].get("energy_wh", 0.0)) for r in per_domain_results), 4),
        "num_edge_models": len(per_domain_results),
    }
    return {
        "method_key": method_key,
        "display_name": display_name,
        "summary": merged_summary,
        "wave_history": merged_waves,
    }
