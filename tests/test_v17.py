import asyncio
import contextlib
import io
import json
import os
import random
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from v17.kube import Testbed, manifests
from v17.launch import main, pending
from v17.mec import Plant, incidents, workload
from v17.stream import Link, Sync, config, http_summary, retention_prompts, run, run_root
from v17.suite import jobs
from v17.workload import Handler, invoke


def setUpModule():
    from trace_fixture import use_test_replay
    use_test_replay()


class PilotTests(unittest.TestCase):
    def test_paper_matrix(self):
        with patch.dict(os.environ, WAKESLEEP_PAPER_B="1"), tempfile.TemporaryDirectory() as tmp:
            cfg = config("full")
            self.assertEqual(len(set(jobs(cfg, "cpu"))), 180)
            matrix = list(jobs(cfg, "gpu"))
            self.assertEqual(len(set(matrix)), 90)
            self.assertEqual({x[1] for x in matrix}, {"alibaba"})
            queue = pending(cfg, "gpu", Path(tmp))
            self.assertEqual({matrix[int(cmd[-1])][3] for _, cmd in queue[:30]}, {"normal", "recovery"})
            self.assertNotIn("paper", config("pilot"))

    def test_one_launch_excludes_a(self):
        cfg = config()
        self.assertEqual(cfg["mode"], "pilot")
        self.assertNotEqual(run_root(cfg), run_root(config("full")))
        with tempfile.TemporaryDirectory() as folder, patch("v17.launch.run_root", return_value=Path(folder)), \
                patch("v17.launch.legacy_jobs", side_effect=AssertionError("A scheduled")), \
                patch("v17.launch.shutil.which", return_value="kubectl"), \
                patch("v17.launch.subprocess.run") as spawn, \
                patch("v17.launch.subprocess.check_output", return_value="0, A800\n1, A800\n2, A800\n3, A800"), \
                patch("v17.launch.retention_prompts") as anchors, \
                patch("v17.launch.schedule", return_value=[]) as schedule, \
                patch("scripts.report_v17.summarize_run", return_value={
                    g: {"complete": n} for g, n in (("cpu", 60), ("gpu", 10), ("k8s", 3))}), \
                contextlib.redirect_stdout(io.StringIO()):
            main(["--devices", "0,1,2,3", "--context", "test", "--url", "http://localhost"])
            plan = json.loads((Path(folder) / "plan.json").read_bytes())
            self.assertEqual((plan["experiment"], plan["legacy"], plan["ticks_per_trajectory"]), ("b", 0, 36))
            self.assertEqual(spawn.call_count, 1)
            self.assertEqual(spawn.call_args.args[0][-4:], ["v17.suite", "cpu", "--mode", "pilot"])
            anchors.assert_called_once_with(Path(folder), "pilot")
            gpu, live = schedule.call_args.args[-2:]
            self.assertEqual((len(gpu), len(live)), (10, 3))
            for _, cmd in (*gpu, *live):
                self.assertEqual(cmd[cmd.index("--mode")+1], "pilot")
            self.assertEqual(live[0][1][-2:], ["--context", "test"])

    def test_a_has_no_pilot(self):
        for selection in ("a", "all"):
            with self.assertRaises(SystemExit) as error, contextlib.redirect_stderr(io.StringIO()):
                main(["--mode", "pilot", "--experiment", selection, "--plan"])
            self.assertEqual(error.exception.code, 2)

    def test_only_anchor_data_is_prepared(self):
        with tempfile.TemporaryDirectory() as temp, patch("v17.stream.get_datasets_dir", return_value=Path(temp)), \
                patch("iot_domains.benchmark_loader._prepare_mmlu_pro",
                      return_value=([{"question": str(i)} for i in range(20)], "TIGER-Lab/MMLU-Pro")) as prepare:
            for _ in range(2):
                self.assertEqual(len(retention_prompts(Path(temp), "pilot")), 20)
            prepare.assert_called_once_with(20, 2026, allow_smoke_synth=False)

    def test_pilot_uses_original_waves_and_carries_state(self):
        cfg = config()
        for src in cfg["sources"]:
            full = list(workload(config("full"), src, 2026))
            pilot = list(workload(cfg, src, 2026))
            self.assertEqual(pilot, [full[(w-1)*12+i] for w in (1, 8, 9, 13, 17, 20) for i in range(0, 12, 2)])
        with tempfile.TemporaryDirectory() as tmp:
            meta = run(cfg, "remote_rule", "alibaba", 2026, "recovery", Path(tmp))
            steps = [json.loads(line) for line in (Path(tmp)/"steps.jsonl").read_bytes().splitlines()]
            self.assertEqual((meta["steps"], meta["timeouts"]), (36, 12))
            self.assertEqual([r["online"] for r in steps], [True]*12 + [False]*12 + [True]*12)
            self.assertEqual(steps[12]["replicas"], steps[24]["replicas"])
            self.assertNotEqual(steps[12]["replicas"], [2]*8)


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.cfg = config("full")

    def test_matrix(self):
        with tempfile.TemporaryDirectory() as folder:
            for group, count in (("gpu", 180), ("cpu", 180), ("k8s", 30)):
                self.assertEqual(len(set(jobs(self.cfg, group))), count)
                queue = pending(self.cfg, group, Path(folder), "test")
                self.assertEqual(len(queue), count)
                self.assertTrue(all(cmd[cmd.index("--mode")+1] == "full" for _, cmd in queue))
        for src in self.cfg["sources"]:
            self.assertEqual(len(list(workload(self.cfg, src, 2026))), 240)

    def test_state_kept_and_scored_on_next_tick(self):
        plant = Plant()
        sc, first = plant.observe(11, 1, [125]+[60]*7)
        self.assertEqual(first["sla_services"], 1)
        action = plant.env.edge_safety_guardrail(sc)
        self.assertFalse(plant.commit(sc, dict(tls_routing=action["tls_routing"]))["valid"])
        info = plant.commit(sc, action)
        self.assertTrue(info["projected_pass"])
        _, second = plant.observe(12, 2, [125]+[60]*7)
        self.assertEqual(second["replicas"][0], 4)
        self.assertEqual(sc.node_states[0]["replicas"], 2)
        self.assertFalse(second["sla_services"])
        sc2, later = plant.observe(144, 13, [60]*8)
        self.assertEqual(sc2.adjacency[1][2], 0.)
        self.assertEqual(sc2.adjacency[0][4], .8)
        self.assertTrue(later["constraints_failed"])
        self.assertNotIn("BOTTLENECK_SVC", sc2.prompt_text)

    def test_censoring(self):
        rows = [dict(sla_services=x) for x in [0,1,0,1,0,0,0,1,0]]
        self.assertEqual(incidents(rows, 3, 10), [
            dict(start=1, recovery_s=30), dict(start=7, recovery_s=None, observed_s=20)])

    def test_recovery(self):
        class Fake:
            def teach(self, cases):
                return [{"ok": True} for _ in cases], {}

            def sleep(self, ready, wave):
                return [sc.wave for sc, _ in ready]

        plant, queue = Plant(), Sync()
        link = Link(self.cfg["links"]["recovery"], 2026)
        for w in range(1, 21):
            sc, _ = plant.observe(w, w, [70]*8)
            queue.record(sc, 1)
            row = dict(wave=w, online=link.online(w, 12*w-1), up_bytes=0, down_bytes=0)
            queue.flush(self.cfg, link, Fake(), row)
            if 9 <= w <= 16:
                self.assertEqual(row["up_bytes"]+row["down_bytes"], 0)
                self.assertNotIn("sleep", row)
            if w == 17:
                self.assertEqual(row["sleep"], [9,10,11,12,13,14])
        self.assertEqual(row["backlog"], 0)

    def test_paired_outages(self):
        with tempfile.TemporaryDirectory() as temp:
            def simulate(method, link):
                return run(self.cfg, method, "alibaba", 2026, link, Path(temp))
            self.assertEqual(simulate("reactive", "normal")["sla_s"],
                             simulate("reactive", "prolonged")["sla_s"])
            self.assertEqual(simulate("remote_rule", "prolonged")["timeouts"], 144)
            self.assertEqual(simulate("remote_rule", "recovery")["timeouts"], 96)

    def test_transition_matches_verifier(self):
        env = Plant().env
        rng = random.Random(2026)
        for reg in env.build_regimes(20):
            for sc in env.generate_wave_scenarios(reg, 3, rng):
                a = dict(env.edge_safety_guardrail(sc), neighbor_adjustments={"2": dict(replicas=18)})
                expected = env.verify_action(sc, a)
                after = sc.to_dict()
                after["node_states"] = env.transition(sc, a)
                check = env.verify_action(type(sc).from_dict(after), dict(primary_service=0, tls_routing=a["tls_routing"]))
                self.assertEqual(expected, check)


class LiveTests(unittest.TestCase):
    def test_isolated_scale(self):
        cfg = config()["k8s"]
        resources = manifests("ns", cfg)["items"]
        self.assertEqual(sum(m["kind"] == "Deployment" for m in resources), 8)
        self.assertEqual(sum(m["kind"] == "Service" for m in resources), 8)
        self.assertTrue(all(m["metadata"]["namespace"] == "ns" for m in resources))
        bed = Testbed("test", cfg, Path("."))
        bed.desired = dict.fromkeys(range(8), 2)
        with patch.object(bed, "kubectl") as cmd:
            info = bed.apply(None, dict(primary_service=4, tls_routing="mtls13_strict", replicas=4,
                                        neighbor_adjustments={"1": dict(replicas=200)}))
            cmd.assert_called_once_with("scale", "deployment/mec-4", "--current-replicas=2", "--replicas=4")
            self.assertEqual(info["rejected"], [1])

    def test_live_sla_includes_sleep(self):
        service = dict(errors=0, count=9, p99_ms=20, failovers=0)
        out = http_summary(config(), [
            dict(elapsed=2.5, services=[dict(service, errors=1)]),
            *[dict(elapsed=1, services=[service]) for _ in range(3)]])
        self.assertEqual(out["sla_s"], 2.5)
        self.assertEqual(out["recovery_median_s"], 2.5)
        self.assertEqual(out["http_requests"], 36)

    def test_real_http_failover(self):
        import http.client
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_port
        connection = http.client.HTTPConnection
        try:
            with patch("v17.workload.http.client.HTTPConnection",
                       side_effect=lambda *a, **kw: connection("127.0.0.1", port, timeout=3)):
                for fault in [0, 1]:
                    _, errors, retry = asyncio.run(invoke("127.0.0.1", f"/call/2/4/{fault}", 0, 4, port))
                    self.assertEqual((errors, retry), (0, fault))
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
