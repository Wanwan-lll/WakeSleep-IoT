import json
import tempfile
import unittest
from pathlib import Path

from wakesleep.cases import generate
from wakesleep.evaluation import counts, evaluate
from wakesleep.mec import Plant, incidents, workload
from wakesleep.replay import POLICIES, replay, schedule, summarize


class DomainTests(unittest.TestCase):
    def test_case_counts_and_disjoint_prompts(self):
        for seed in (2026, 2027, 2028):
            names = []
            for name, _, waves, rewired in generate(seed):
                names.append(name)
                self.assertEqual((len(waves), len(rewired)), (20, 40))
                for wave in waves:
                    wake, test = wave["wake_scenarios"], wave["eval_scenarios"]
                    self.assertEqual((len(wake), len(test)), (6, 9))
                    prompts = {s["prompt_text"] for s in test}
                    self.assertEqual(len(prompts), 9)
                    self.assertTrue(prompts.isdisjoint(s["prompt_text"] for s in wake))
            self.assertEqual(names, ["telecom_oran", "edge_mec_k8s", "industrial_microgrid"])

    def test_report_denominators(self):
        rows = evaluate()
        self.assertEqual(len(rows), 660)
        self.assertEqual([r["cases"] for r in counts(rows)], [180] * 3 + [40] * 3)
        self.assertEqual(sum(r["passed"] for r in rows), sum(r["passed"] for r in counts(rows, "hop")))

    def test_rewiring_changes_graphs(self):
        for _, _, waves, rewired in generate():
            prior = [s["adjacency"] for w in waves for s in w["wake_scenarios"]]
            for s in rewired:
                self.assertNotIn(s["adjacency"], prior)


class ReplayTests(unittest.TestCase):
    def test_paired_workloads(self):
        runs = [list(replay(name, link="random")) for name in POLICIES]
        self.assertEqual(len(runs), 5)
        paths = [[(s["wave"], s["online"], s["rps"]) for s in run] for run in runs]
        self.assertTrue(all(path == paths[0] for path in paths))

    def test_pilot_subsamples_full_schedule(self):
        full = list(workload(schedule("full"), "synthetic", 2026))
        pilot = list(workload(schedule("pilot"), "synthetic", 2026))
        self.assertEqual(len(full), 240)
        self.assertEqual(pilot, [full[(w - 1) * 12 + t]
                                 for w in (1, 8, 9, 13, 17, 20) for t in range(0, 12, 2)])

    def test_outage_carries_the_last_action_forward(self):
        rows = list(replay("remote_rule", link="recovery"))
        self.assertEqual(len(rows), 36)
        self.assertEqual(summarize(rows)["timeouts"], 12)
        for row in rows[12:24]:
            self.assertFalse(row["online"])
            self.assertEqual(row["up_bytes"] + row["down_bytes"], 0)
            self.assertFalse(row["changed"])
        self.assertTrue(rows[24]["online"])
        self.assertEqual(rows[12]["replicas"], rows[24]["replicas"])

    def test_local_control_is_offline_capable(self):
        rows = list(replay("reactive", link="prolonged", mode="full"))
        self.assertEqual(summarize(rows)["offline_ticks"], 144)
        self.assertEqual(summarize(rows)["timeouts"], 0)
        self.assertEqual(rows[144]["topology"], ((1, 2), (0, 4)))

    def test_delayed_effect(self):
        plant = Plant()
        case, first = plant.observe(11, 1, [125] + [60] * 7)
        self.assertEqual(first["sla_services"], 1)
        plant.commit(case, plant.env.edge_safety_guardrail(case))
        _, after = plant.observe(12, 2, [125] + [60] * 7)
        self.assertEqual(first["replicas"][0], 2)
        self.assertEqual(after["replicas"][0], 4)
        self.assertEqual(after["sla_services"], 0)

    def test_censoring(self):
        rows = [dict(sla_services=x) for x in (0, 1, 0, 1, 0, 0, 0, 1, 0)]
        self.assertEqual(incidents(rows, 3, 10), [
            dict(start=1, recovery_s=30), dict(start=7, recovery_s=None, observed_s=20)])

    def test_explicit_trace(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.json"
            with self.assertRaises(FileNotFoundError):
                list(replay("hold", trace=path))
            services = [{"relative_rate": [1.0] * 40} for _ in range(8)]
            path.write_text(json.dumps({"services": services}), encoding="utf-8")
            self.assertEqual(len(list(replay("hold", trace=path))), 36)


if __name__ == "__main__":
    unittest.main()
