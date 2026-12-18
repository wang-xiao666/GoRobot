"""Privileged control using the explicit work order and no learned weights or video."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .demonstrations import ROOT
from .policy import VideoPolicy
from .rig import Robot
from .verification import SEED, jobs, run_trial, summarize


def scripted(task):
    curves = {
        k: np.linspace(0.0, 1.0, 1001)
        for k in ("left", "right", "shaft", "thread", "seat", "drive", "return")
    }
    return VideoPolicy(
        curves, 0.25 * np.eye(2), 0.60, 1.0 if task == "thread" else -1.0
    )


def baseline(job):
    scene, _ = job
    return run_trial(robot, scene, scripted(scene.task))


if __name__ == "__main__":
    robot = Robot()
    out = ROOT / "video"
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(16) as pool:
        rows = list(pool.map(baseline, jobs(840)))
    report = {"seed": SEED, "explicit_task": summarize(rows)}
    print(report, flush=True)
    (out / "reference.json").write_text(json.dumps(report, indent=2))
    (out / "reference-rows.json").write_text(json.dumps(rows, allow_nan=False))
