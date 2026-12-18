"""Sensitivity to hand closure, wrist motion and the learnt time profiles."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .evaluate import ROOT, TASKS, cases, judge
from .learn import load
from .rig import Robot
from .task import execute


def run(job):
    s, control = job
    curves = policy.copy()
    if control == "linear":
        curves = {k: np.linspace(0.0, 1.0, 1001) for k in curves}
    elif control == "fixed_wrist":
        curves["drive"] = np.zeros(1001)
        curves["return"] = np.ones(1001)
    else:
        curves[control] = np.zeros(1001)
    try:
        r = execute(arm, s, curves)
        return not judge(s, r)
    except ValueError:
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-linear", action="store_true", help="对全部验证工况运行匀速对照")
    full = parser.parse_args().full_linear
    arm, policy = Robot(), load()
    rows = list(cases("val", 840 if full else 10))
    out = {}
    with ProcessPoolExecutor(16 if full else 5) as pool:
        for task in TASKS:
            out[task] = {}
            controls = ["left", "right", "linear"] + (["fixed_wrist"] if task == "thread" else [])
            for control in (["linear"] if full else controls):
                trials = [(s, control) for s in rows if s.task == task]
                results = list(pool.map(run, trials))
                passed = sum(results)
                print(task, control, passed, len(trials), flush=True)
                out[task][control] = [passed, len(trials)]
                if full:
                    out[task]["failed_indices"] = [i for i, ok in enumerate(results) if not ok]
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / ("linear.json" if full else "controls.json")).write_text(json.dumps(out, indent=2))
