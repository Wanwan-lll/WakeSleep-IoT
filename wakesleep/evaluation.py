"""Evaluate a policy against the same independent cases as the three-domain study."""
from collections import Counter
from collections.abc import Callable

from .cases import generate
from .domains.base import BaseIoTDomainEnv, IoTScenario

Policy = Callable[[BaseIoTDomainEnv, IoTScenario], dict]


def guardrail(env, case):
    """Simulator-provided single-node response, with access to the incident location."""
    return env.edge_safety_guardrail(case)


def evaluate(policy: Policy = guardrail, seed: int = 2026) -> list[dict]:
    """Score actions directly, before any optional hardware-limit projection."""
    records = []
    for domain, env, waves, rewired in generate(seed):
        for split, cases in (("eval", (x for w in waves for x in w["eval_scenarios"])),
                             ("rewired", rewired)):
            for payload in cases:
                case = IoTScenario.from_dict(payload)
                action = policy(env, case)
                verdict = env.verify_action(case, action)
                records.append(dict(domain=domain, split=split, wave=case.wave,
                                    scenario_id=case.scenario_id, hop=case.hop_difficulty,
                                    passed=verdict.passed, stale=verdict.is_stale_policy,
                                    hardware_violation=verdict.hw_envelope_violated))
    return records


def counts(records, group="domain"):
    """Report integer numerators and denominators separately for each split."""
    total, passed = Counter(), Counter()
    for row in records:
        key = row["split"], row[group]
        total[key] += 1
        passed[key] += int(row["passed"])
    return [{"split": k[0], group: k[1], "passed": passed[k], "cases": n}
            for k, n in sorted(total.items())]
