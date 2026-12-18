"""Counterfactual checks on frozen predictions, separate from the accuracy report."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .arm import Arm
from .data import manifest, prefix
from .evaluate import score, stats
from .policy import predict
from .scenes import TASKS


def check(job):
    root, current, other = job
    robot = Arm()
    results = {}
    with np.load(root / "policy.npz") as weights:
        for name in ["mismatched_video"] + (["reverse_spin"] if current["task"] == "thread" else []):
            source = other if name == "mismatched_video" else current
            frames = prefix(root / "val" / (source["id"] + ".mp4"))
            actions = predict(weights, current["task"], frames)
            if name == "reverse_spin":
                actions[:, -1] *= -1
            try:
                trace, _, _ = robot.execute(np.array(current["start"]), actions)
                results[name] = score(current, trace)
            except ValueError as e:
                results[name] = {"success": False, "reason": str(e)}
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    summary = {}
    with ProcessPoolExecutor(8) as pool:
        for task in TASKS:
            rows = [row for row in manifest(root, "val") if row["task"] == task][:100]
            results = list(pool.map(check, [(root, r, s) for r, s in zip(rows, rows[1:] + rows[:1])]))
            summary[task] = {k: stats([r[k] for r in results]) for k in results[0]}
    print(summary)
    (root / "controls.json").write_text(json.dumps(summary, indent=2))
