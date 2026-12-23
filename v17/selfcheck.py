"""Synthetic calibration for paper B. Only frozen generation/training settings cross into evaluation."""
import argparse
import hashlib
import json
import math
import random
from collections import deque
from pathlib import Path

from v17.mec import Plant, valid, workload
from v17.stream import config, encode, fingerprint, paper_prompt, run, save

METHODS = ("ours_8b", "ours_4b", "cloud31b_action_distill")
WAVES = [1, 8, 9, 13, 17, 20]
TRAIN_SEED, PROBE_SEED = 1101, 1102
ROUNDS = 3


def calibration(cfg):
    if {TRAIN_SEED, PROBE_SEED}.intersection(cfg["seeds"]):
        raise ValueError("Calibration seeds overlap evaluation seeds")
    return dict(cfg, mode="calibration", seeds=[TRAIN_SEED], sources=["synthetic"],
                gpu_sources=["synthetic"], wave_ids=WAVES, waves=len(WAVES),
                steps_per_wave=2, teacher_cases=3)


def probes(cfg):
    # Independent observations never used in a Sleep batch or anchor buffer.
    plant = Plant()
    subset = dict(cfg, wave_ids=[1, 9, 13, 17], steps_per_wave=1)
    return [paper_prompt(plant.observe(i, w, rates)[0])
            for i, (w, rates) in enumerate(workload(subset, "synthetic", PROBE_SEED))]


def score(engine, cases):
    from iot_domains.base import extract_json_action
    texts = engine.wrapper.generate_wake_actions(
        cases, batch_size=len(cases), max_new_tokens=engine.spec["max_new_tokens"],
        max_input_tokens=engine.spec["max_input_tokens"], max_nodes=engine.arch["max_nodes"])["texts"]
    if len(texts) != len(cases):
        raise ValueError("Missing validation decisions")
    result = dict(valid=0, passed=0, unsafe=0, loss=0.)
    for sc, text in zip(cases, texts):
        act = extract_json_action(text)
        if not valid(act):
            result["loss"] += 1.
            continue
        result["valid"] += 1
        ver = engine.env.verify_action(sc, act)
        result["passed"] += int(ver.passed)
        result["unsafe"] += int(ver.hw_envelope_violated)
        phi = float(ver.phi_violation)
        if not math.isfinite(phi) or phi < 0:
            raise ValueError("Invalid physical violation")
        result["loss"] += phi / (10. + phi)
    return result


def regressed(old, new):
    return (new["valid"] < old["valid"] or new["passed"] < old["passed"]
            or new["unsafe"] > old["unsafe"] or new["loss"] > old["loss"] + 1e-6)


def guarded_update(engine, ready, wave, cases):
    """A rejected calibration update must not increment the version or count as training used."""
    import torch
    from v17.deploy import mutable_state

    def state():
        return mutable_state(engine.wrapper, engine.start, engine.end)

    before = score(engine, cases)
    previous = {k: v.detach().to("cpu", copy=True) for k, v in state().items()}
    version, policy, anchors = engine.version, engine.last_policy, list(engine.anchors)
    rng = engine.rng.getstate(), random.getstate(), torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state() if torch.cuda.is_available() else None

    @torch.no_grad()
    def rollback():
        current = state()
        if current.keys() != previous.keys():
            raise RuntimeError("Changed model layout during calibration")
        for k, param in current.items():
            param.copy_(previous[k])
            if not torch.equal(param.cpu(), previous[k]):
                raise RuntimeError("Could not restore " + k)
        engine.version, engine.last_policy, engine.anchors = version, policy, anchors
        engine.rng.setstate(rng[0])
        random.setstate(rng[1])
        torch.set_rng_state(rng[2])
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng)

    try:
        update = engine.train(ready, wave)
        if engine.version != version+1 or update["version"] != engine.version:
            raise RuntimeError("Wrong model version after Sleep")
        current = state()
        if current.keys() != previous.keys():
            raise RuntimeError("Missing model tensors after Sleep")
        finite = all(torch.isfinite(p).all().item() for p in current.values())
        after = score(engine, cases) if finite else None
        changed = any(not torch.equal(p.detach().cpu(), previous[k]) for k,p in current.items())
    except Exception:
        rollback()
        raise
    rejected = not finite or not changed or regressed(before, after)
    if rejected:
        rollback()
    update.update(validation_before=before, validation_after=after,
                  rolled_back=rejected, finite=finite, weights_changed=changed, active_version=engine.version)
    print("[validation]", wave, before, after, "rollback", rejected, flush=True)
    return update


def audit(rows, summary):
    if len(rows) != 12 or [r["wave"] for r in rows] != [w for w in WAVES for _ in range(2)]:
        raise ValueError("Incomplete calibration")
    if any(r["online"] != (r["wave"] not in (9,13)) for r in rows):
        raise ValueError("Incorrect outage boundary")
    if summary["offline_http_bytes"] or any(
        not r["online"] and any(r.get(k) for k in ("uploaded","delivered","teacher_responses","sleep"))
        for r in rows
    ):
        raise ValueError("Offline teacher activity")
    updates = [r["sleep"] for r in rows if "sleep" in r]
    rejected = [r["rejected_update"] for r in rows if "rejected_update" in r]
    first = next((r.get("sleep", r.get("rejected_update")) for r in rows
                  if "sleep" in r or "rejected_update" in r), None)
    improved = bool(updates and regressed(updates[-1]["validation_after"],first["validation_before"]))
    teacher = summary["delivered"]/max(1,summary["uploaded"])
    valid_rate = sum(r["valid"] for r in rows)/len(rows)
    offline = sum(r.get("enqueued",0) for r in rows if not r["online"])
    reconnect = summary["reconnected_update_used"]
    changes = sum(bool(r["valid"] and r["action"].get("neighbor_adjustments")) for r in rows)
    flags = []
    if teacher < .8:
        flags.append("teacher")
    if valid_rate < .95 or not changes:
        flags.append("output")
    if not summary["updates_used"]:
        flags.append("no_update")
    if not offline or not reconnect:
        flags.append("reconnect")
    if summary["backlog_end"]:
        flags.append("backlog")
    if rejected or not improved:
        flags.append("learning")
    return dict(teacher_rate=teacher, valid_rate=valid_rate, joint_actions=changes,
                uploaded=summary["uploaded"], delivered=summary["delivered"],
                backlog_end=summary["backlog_end"], sync_wave=summary["first_empty_after_w16"],
                updates=summary["updates_used"], offline_enqueued=offline, reconnected=reconnect,
                rollbacks=len(rejected), improved=improved, flags=flags,
                before=first["validation_before"] if first else None,
                after=updates[-1]["validation_after"] if updates else None)


def worker(method, folder, url):
    from v17.gpu import Engine
    cfg = config("full")
    check = calibration(cfg)
    settings = json.loads((folder/"settings.json").read_bytes())
    dest = folder/method
    dest.mkdir(exist_ok=True)
    (dest/"teacher.jsonl").write_bytes(b"")
    engine = Engine(method, TRAIN_SEED, url, dest, "full", paper=settings)
    cases = probes(check)
    engine.sleep = lambda ready,wave: guarded_update(engine,ready,wave,cases)
    res = run(check, method, "synthetic", TRAIN_SEED, "recovery", dest, engine=engine)
    rows = [json.loads(x) for x in (dest/"steps.jsonl").read_bytes().splitlines()]
    save(dest/"audit.json", audit(rows,res))


def tune(settings, flags):
    out = settings.copy()
    if flags & {"teacher","no_update","reconnect","infra","backlog"}:
        out["teacher_style"] = min(2, out["teacher_style"]+1)
        out["teacher_tokens"] = min(1792, out["teacher_tokens"]+256)
    if "output" in flags:
        out["wake_tokens"] = min(1024, out["wake_tokens"]+256)
    if "learning" in flags:
        out["lr_scale"] = max(.25, out["lr_scale"]*.5)
    return out


def rank(attempt):
    values = list(attempt["audits"].values())
    return (sum(r["reconnected"] for r in values),sum(r["improved"] for r in values),
            sum(r["valid_rate"] for r in values),sum(r["teacher_rate"] for r in values),
            -sum(r["rollbacks"] for r in values))


def frozen(root, cfg):
    data = json.loads((root/"frozen.json").read_bytes())
    if data["release"] != fingerprint(cfg) or data["sha256"] != hashlib.sha256(encode(data["settings"])).hexdigest():
        raise RuntimeError("Frozen configuration mismatch")
    return data


def calibrate(root, cfg, devices, url, schedule):
    if (root/"frozen.json").exists():
        return frozen(root,cfg)
    if any((root/"gpu").glob("*/summary.json")):
        raise RuntimeError("Cannot recalibrate over existing test results")
    checkdir = root/"selfcheck"
    checkdir.mkdir(exist_ok=True)
    save(checkdir/"anchors.json", json.loads((root/"anchors.json").read_bytes()))
    settings = cfg["paper"].copy()
    history, eligible = [], []
    for n in range(1, ROUNDS+1):
        folder = checkdir/f"round-{n}"
        folder.mkdir(exist_ok=True)
        print("[selfcheck]", n, settings, flush=True)
        save(folder/"settings.json", settings)
        queue = deque((method, ["v17.selfcheck","--method",method,"--folder",str(folder)])
                      for method in METHODS)
        failures = schedule(folder, devices, url, queue, deque(), timeout_s=7200)
        reports = {m:json.loads((folder/m/"audit.json").read_bytes()) for m in METHODS if m not in failures}
        flags = set().union(*(r["flags"] for r in reports.values()))
        if failures:
            flags.add("infra")
        attempt = dict(round=n, settings=settings, audits=reports, failed=failures, flags=sorted(flags))
        history.append(attempt)
        save(checkdir/"history.json", history)
        print("[selfcheck]", json.dumps(attempt), flush=True)
        if not failures and all(r["updates"] > 0 and r["valid_rate"] > 0 for r in reports.values()):
            eligible.append(attempt)
            if not flags:
                break
        settings = tune(settings,flags)
    if not eligible:
        save(root/"failed.json", ["selfcheck: no complete round with usable updates for all learners"])
        raise RuntimeError("Calibration blocked. See selfcheck/history.json and per-method logs")
    best = max(eligible,key=rank) if flags else eligible[-1]
    record = dict(release=fingerprint(cfg),settings=best["settings"],round=best["round"],
                  sha256=hashlib.sha256(encode(best["settings"])).hexdigest(),
                  status="warning" if best["flags"] else "passed",warnings=best["flags"])
    save(root/"frozen.json",record)
    print("[selfcheck] frozen",record,flush=True)
    return record


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method",choices=METHODS,required=True)
    parser.add_argument("--folder",type=Path,required=True)
    parser.add_argument("--url",required=True)
    args=parser.parse_args()
    worker(args.method,args.folder,args.url)
