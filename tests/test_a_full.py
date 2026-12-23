"""CPU regressions for the full A data gate. No models or public downloads."""
import random
import unittest

from common.env_resolver import load_a_config
from iot_domains.benchmark_loader import build_domain_registry, disjoint_eval


class FullDataTests(unittest.TestCase):
    def test_full_split_and_noop(self):
        cfg = load_a_config()
        spec = cfg["modes"]["full"]
        for seed in (2026, 2027, 2028):
            rng = random.Random(seed + 303)
            for name, env in build_domain_registry(cfg).items():
                regs = env.build_regimes(spec["num_waves"])
                for reg in regs:
                    wake = env.generate_wave_scenarios(reg, spec["wake_per_domain"], rng, "wake")
                    ev = env.generate_wave_scenarios(reg, spec["eval_per_domain"], rng, "eval")
                    wave = dict(regime=reg, wake_scenarios=[s.to_dict() for s in wake],
                                eval_scenarios=[s.to_dict() for s in ev])
                    disjoint_eval(wave, env, seed)
                    self.assertEqual(disjoint_eval(wave, env, seed), [])
                    prompts = {row["prompt_text"] for row in wave["eval_scenarios"]}
                    self.assertEqual(len(prompts), len(ev))
                    self.assertTrue(prompts.isdisjoint(s.prompt_text for s in wake))
                    if name == "industrial_microgrid":
                        for sc in wake + ev:
                            noop = dict(primary_bus=sc.meta["root_node"], pcc_mode=reg["req_pcc"])
                            self.assertFalse(env.verify_action(sc, noop).passed, sc.scenario_id)
                env.generate_rewired_scenarios(regs[-1], spec["rewire_eval_per_domain"], rng)
