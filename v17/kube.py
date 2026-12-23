"""Run an isolated in-cluster HTTP workload, scale it, and read the effects back."""
import json
import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from iot_domains.base import iter_neighbor_adjustments
from v17.mec import endpoints, valid
from v17.stream import save


def manifests(ns, conf):
    script = Path(__file__).with_name("workload.py").read_text(encoding="utf-8")
    items = [dict(apiVersion="v1", kind="ConfigMap", metadata=dict(name="code", namespace=ns),
                  data={"workload.py": script})]
    for i in range(9):
        driver = i == 8
        name = "driver" if driver else f"mec-{i}"
        meta = dict(name=name, namespace=ns)
        label = dict(app=name)
        container = dict(name="worker", image=conf["image"],
                         command=["python", "-B", "/app/workload.py", "drive" if driver else "serve"],
                         env=[dict(name="REQUEST_MS", value=str(conf["request_ms"]))],
                         volumeMounts=[dict(name="code", mountPath="/app", readOnly=True)],
                         resources=dict(requests=dict(cpu="500m" if driver else "50m", memory="64Mi"),
                                        limits=dict(cpu="2" if driver else "500m", memory="256Mi")),
                         securityContext=dict(allowPrivilegeEscalation=False, capabilities=dict(drop=["ALL"])))
        pod = dict(containers=[container], automountServiceAccountToken=False,
                   securityContext=dict(runAsNonRoot=True, runAsUser=10001, seccompProfile=dict(type="RuntimeDefault")),
                   volumes=[dict(name="code", configMap=dict(name="code"))])
        if driver:
            items.append(dict(apiVersion="v1", kind="Pod", metadata=meta, spec=dict(pod, restartPolicy="Never")))
        else:
            container["readinessProbe"] = dict(httpGet=dict(path="/ready", port=8080), periodSeconds=2)
            items.append(dict(apiVersion="apps/v1", kind="Deployment", metadata=meta, spec=dict(
                replicas=2, selector=dict(matchLabels=label),
                template=dict(metadata=dict(labels=label), spec=pod))))
            items.append(dict(apiVersion="v1", kind="Service", metadata=meta,
                              spec=dict(selector=label, ports=[dict(port=8080, targetPort=8080)])))
    return dict(apiVersion="v1", kind="List", items=items)


class Testbed:
    def __init__(self, context, conf, folder):
        if not context:
            raise ValueError("Explicit test context required")
        self.context, self.conf, self.folder = context, conf, folder
        self.ns = "ws-v17-" + uuid.uuid4().hex[:12]
        self.uid = None
        self.seq = self.offset = 0
        self.pending = {}

    def kubectl(self, *args, data=None, namespaced=True, timeout=90):
        cmd = ["kubectl", "--context", self.context]
        if namespaced:
            cmd.extend(["--namespace", self.ns])
        result = subprocess.run([*cmd, *args], check=True, text=True, timeout=timeout,
                                input=json.dumps(data) if data is not None else None,
                                stdout=subprocess.PIPE)
        return result.stdout

    def setup(self):
        ns = json.loads(self.kubectl("create", "namespace", self.ns, "-o", "json", namespaced=False))
        self.uid = ns["metadata"]["uid"]
        save(self.folder / "namespace.json", dict(name=self.ns, context=self.context, uid=self.uid))
        try:
            self.kubectl("create", "-f", "-", data=manifests(self.ns, self.conf))
            self.kubectl("wait", "--for=condition=Available", "deployment", "--all", "--timeout=300s", timeout=330)
            self.kubectl("wait", "--for=condition=Ready", "pod/driver", "--timeout=300s", timeout=330)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.uid:
            ns = json.loads(self.kubectl("get", "namespace", self.ns, "-o", "json", namespaced=False))
            if ns["metadata"]["uid"] != self.uid:
                raise RuntimeError("Test namespace identity changed")
            self.kubectl("delete", "namespace", self.ns, "--wait=false", namespaced=False)
            self.uid = None

    def observe(self, wave, rates, finish=False):
        edge = endpoints(wave)
        (a, b), (c, d) = edge or ((1, 2), (0, 4))
        self.seq += 1
        spec = dict(seq=self.seq, rates=rates, timeout=self.conf["request_timeout_s"],
                    since=self.offset, route=[a, b, c, d, int(bool(edge))])
        result = json.loads(self.kubectl("exec", "-i", "driver", "--", "python", "-B", "/app/workload.py",
                                         "command", data=spec))
        self.offset = result["offset"]
        rounds = [r for r in result["rounds"] if not finish or r["seq"] < self.seq]
        with (self.folder / "requests.jsonl").open("a", encoding="utf-8") as f:
            for sample in rounds:
                f.write(json.dumps(sample) + "\n")
        if finish:
            return
        ds = json.loads(self.kubectl("get", "deployments", "-o", "json"))["items"]
        self.desired = {int(x["metadata"]["name"].split("-")[1]): x["spec"]["replicas"] for x in ds}
        ready = {int(x["metadata"]["name"].split("-")[1]): x["status"].get("readyReplicas", 0) for x in ds}
        services = rounds[-1]["services"]
        for i, s in enumerate(services):
            if i in self.pending and ready[i] == self.pending[i][0]:
                s["ready_observed_s"] = time.monotonic()-self.pending.pop(i)[1]
            s.update(ready=ready[i], desired=self.desired[i], rps=rates[i],
                     utilization_pct=round(100 * rates[i]*self.conf["request_ms"]/1000/max(1, ready[i]), 1))
        return dict(services=services, rounds=len(rounds), target_ms=self.conf["target_ms"],
                    max_replicas=self.conf["replicas_max"], pending=list(self.pending))

    def apply(self, sc, action):
        info = dict(delta=[0]*8, changed=False, valid=valid(action), rejected=[], scale_errors=[])
        if not info["valid"]:
            return info
        targets = dict([(action["primary_service"], action)] +
                       iter_neighbor_adjustments(action.get("neighbor_adjustments"), 8))

        def scale(item):
            i, new = item
            count = new.get("replicas")
            if type(count) is not int or not 1 <= count <= self.conf["replicas_max"]:
                info["rejected"].append(i)
                return
            old = self.desired[i]
            if old == count:
                return
            try:
                self.kubectl("scale", f"deployment/mec-{i}", f"--current-replicas={old}", f"--replicas={count}")
                self.pending[i] = (count, time.monotonic())
                info["delta"][i] = count-old
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                info["scale_errors"].append(i)
        start = time.monotonic()
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(scale, targets.items()))
        info.update(changed=any(info["delta"]), apply_s=time.monotonic()-start)
        return info
