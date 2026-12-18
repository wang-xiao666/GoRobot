"""Locked policy check on a third KIT operator and a different simulation seed."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from .demonstrations import ROOT, WEIGHTS, kit_frames
from .evaluate import cases
from .extra import regions
from .policy import infer
from .recurrence import GATE
from .rig import Robot
from .verification import demonstration, run_trial, summarize

SEED = 77432934


def test_pair(job):
    i, s = job
    rows = []
    for key, scene in [(i % 2, s), (2 + i % 20, replace(s, task="thread"))]:
        rows.append({"clip": key, **run_trial(robot, scene, policies[key])})
    return rows


if __name__ == "__main__":
    records = []
    policies = []
    for k in (2, 5):
        name, frames = demonstration(k)
        policies.append(infer(frames))
        records.append({"source": name, "decision": policies[-1].action})
    reaches = []
    for i in range(10):
        reaches.append(infer(kit_frames(ROOT, 5, i, 0)).action)
        for first in regions(5, i):
            frames = list(kit_frames(ROOT, 5, i, first))
            policy = infer(frames)
            policies.append(policy)
            records.append(
                {
                    "source": f"kit5-{i}-{first}",
                    "decision": policy.action,
                    "score": policy.score,
                    "readiness": policy.readiness,
                }
            )
    if len(policies) != 22:
        raise ValueError("unexpected KIT windows")
    print(reaches, [p.action for p in policies], flush=True)
    robot = Robot()
    tasks = enumerate(list(cases("val", 60, seed=SEED))[:60])
    with ProcessPoolExecutor(8) as pool:
        trials = [r for pair in pool.map(test_pair, tasks) for r in pair]
    result = {
        "seed": SEED,
        "model_sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
        "gate_sha256": hashlib.sha256(GATE.read_bytes()).hexdigest(),
        "kit_reach_decisions": reaches,
        "demonstrations": records,
        "paired": summarize(trials),
    }
    print(result["paired"], flush=True)
    (ROOT / "unseen.json").write_text(json.dumps(result, indent=2))
    (ROOT / "unseen-rows.json").write_text(json.dumps(trials, allow_nan=False))
