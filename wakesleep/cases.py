"""Generate the three-domain benchmark using the original RNG and split order."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .domains.edge_mec_k8s import EdgeMECK8sEnv
from .domains.industrial_microgrid import IndustrialMicrogridEnv
from .domains.telecom_oran import TelecomORANEnv


def domains():
    # One random stream is shared across domains. Preserve this order.
    return {
        "telecom_oran": TelecomORANEnv(),
        "edge_mec_k8s": EdgeMECK8sEnv(),
        "industrial_microgrid": IndustrialMicrogridEnv(),
    }


def disjoint_eval(wave, env, seed):
    """Keep Wake and the main RNG unchanged. Resample collisions at the same hop."""
    seen = {x["prompt_text"] for x in wave["wake_scenarios"]}
    changed = []
    for i, row in enumerate(wave["eval_scenarios"]):
        if row["prompt_text"] in seen:
            rng = random.Random(f"{seed}:{row['scenario_id']}")
            for _ in range(128):
                # Same index preserves scenario ID and difficulty in all three domains.
                new = env.generate_wave_scenarios(wave["regime"], i + 1, rng, "eval")[-1]
                if new.prompt_text not in seen:
                    if new.scenario_id != row["scenario_id"] or new.hop_difficulty != row["hop_difficulty"]:
                        raise ValueError("Changed scenario ID or hop")
                    wave["eval_scenarios"][i] = row = new.to_dict()
                    changed.append(new.scenario_id)
                    break
            else:
                raise ValueError(f"Cannot separate {row['scenario_id']}")
        seen.add(row["prompt_text"])
    return changed


def generate(seed=2026):
    """Yield each simulator with its 20 waves and 40 final rewiring cases."""
    rng = random.Random(seed + 303)
    for name, env in domains().items():
        regimes = env.build_regimes(20)
        waves = []
        for reg in regimes:
            wake = env.generate_wave_scenarios(reg, 6, rng, "wake")
            evaluation = env.generate_wave_scenarios(reg, 9, rng, "eval")
            wave = dict(regime=reg, wake_scenarios=[s.to_dict() for s in wake],
                        eval_scenarios=[s.to_dict() for s in evaluation])
            disjoint_eval(wave, env, seed)
            waves.append(wave)
        rewired = [s.to_dict() for s in env.generate_rewired_scenarios(regimes[-1], 40, rng)]
        yield name, env, waves, rewired


def export(directory: Path, seed=2026):
    """Write only synthetic scenarios and simulation metadata."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, _, waves, rewired in generate(seed):
        for label, payload in (("domain", waves), ("rewired", rewired)):
            target = directory / f"{label}_{name}.json"
            target.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                              encoding="utf-8", newline="\n")
            print(target)
