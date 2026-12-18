"""Independent physical trials, no rendered training observations."""

import argparse
import hashlib
import json
import multiprocessing
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .learn import MODEL, load
from .rig import Robot
from .task import Case, execute

TASKS = ["shaft", "thread"]
ROOT = Path("build/human")
# Held out dimensions, component angles, transverse offsets and thread pitches.
GRIDS = {
    "dev": ([8, 10, 12, 14, 16], [2, 6, 10, 14], [8, 14, 20, 26], [1.4, 1.8, 2.2]),
    "val": (
        [7, 9, 11, 13, 15, 16.5],
        [0, 4, 8, 12, 16],
        [10, 13, 17, 19, 22, 25, 28],
        [1.5, 1.7, 2.0, 2.4],
    ),
}


def cases(split, count, seed=287541):
    sizes, angles, offsets, pitches = GRIDS[split]
    for task in TASKS:
        rng = np.random.default_rng([seed, int(split == "val"), int(task == "thread")])
        pairs = [(size, offset) for size in sizes for offset in offsets]
        for i in range(count):
            if i % len(pairs) == 0:
                rng.shuffle(pairs)
            size, offset = pairs[i % len(pairs)]
            a, b = rng.choice(angles, 2) * rng.choice([-1, 1], 2)
            pos = rng.uniform([-438, -10, -80], [-402, 10, -40]).tolist()
            shift = []
            for sign in [1, -1]:
                theta = rng.uniform(0, np.pi * 2)
                shift.append(
                    [offset * np.cos(theta), float(sign * rng.uniform(15, 30)), offset * np.sin(theta)]
                )
            yield Case(task, size, float(rng.choice(pitches)), int(a), int(b), pos, shift)


def judge(s, r):
    if r["fingers"] > 2.0:
        return "hand speed"
    if r["hits"]:
        return "arm collision"
    if np.any(np.array(r["speed"]) > np.deg2rad([175, 175, 270, 300, 240, 240, 240])):
        return "joint speed"
    if r["both"] < 0.99 or r["slip"] > 1.5:
        return "lost grasp"
    if r["peak"] > (0.35 if s.task == "thread" else 0.6):
        return "lateral interference"
    if s.task == "shaft":
        if abs(r["depth"] - s.diameter) > 0.25:
            return "depth"
    else:
        if not 2 <= r["turns"] <= 2.12:
            return "rotation"
        if r["lead"] > 0.15 or abs(r["depth"] - 2 * s.pitch) > 0.30:
            return "pitch error"
    return ""


def initialize():
    global arm, weights
    arm = Robot()
    weights = load()


def trial(s):
    try:
        metrics = execute(arm, s, weights)
        failure = judge(s, metrics)
    except ValueError as error:
        metrics = {}
        failure = str(error)
    return dict(case=asdict(s), reason=failure, success=not failure, **metrics)


def evaluate(split, count, workers, show=False, speed=2.0):
    initialize()
    rows = list(cases(split, count))
    results = {}
    if show:
        from .view import Display

        display = Display(arm, speed)
        try:
            for i in range(2 * count):
                idx = (i % 2) * count + i // 2
                s = rows[idx]
                display.begin(s, i + 1, len(rows))
                try:
                    metrics = execute(arm, s, weights, watch=display.step)
                    failure = judge(s, metrics)
                except ValueError as error:
                    metrics = {}
                    failure = str(error)
                display.end(s, failure)
                results[idx] = dict(case=asdict(s), reason=failure, success=not failure, **metrics)
                print(i + 1, s.task, failure or "PASS", flush=True)
                if display.quit:
                    break
        finally:
            display.close()
    todo = [i for i in range(len(rows)) if i not in results]
    if todo:
        # Fork before initializing GL in normal batch runs. Recreate the
        # worker state after a live display to avoid forking Qt or EGL.
        options = {}
        if show:
            options.update(mp_context=multiprocessing.get_context("spawn"), initializer=initialize)
        with ProcessPoolExecutor(workers, **options) as pool:
            for i, result in zip(todo, pool.map(trial, [rows[i] for i in todo])):
                results[i] = result
    out = [results[i] for i in range(len(rows))]
    ROOT.mkdir(exist_ok=True, parents=True)
    summary = {"model_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest()}
    for task in TASKS:
        group = [r for r in out if r["case"]["task"] == task]
        failed = Counter(r["reason"] for r in group if not r["success"])
        n = count - sum(failed.values())
        print(task, n, count, n / count, failed, flush=True)
        summary[task] = {"success": n, "total": count, "rate": n / count, "failures": failed}
    (ROOT / f"{split}-bimanual.json").write_text(json.dumps(out, allow_nan=False))
    (ROOT / f"{split}-summary.json").write_text(json.dumps(summary, indent=2))
    return all(summary[t]["rate"] > 0.90 for t in TASKS)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["dev", "val"])
    p.add_argument("--count", type=int)
    p.add_argument("--workers", type=int, default=16)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--headless", action="store_false", dest="show")
    mode.add_argument("--show", action="store_true", dest="show")
    p.set_defaults(
        show=bool(sys.stdout.isatty() and (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")))
    )
    p.add_argument("--speed", type=float, default=2.0)
    a = p.parse_args()
    if not 0.25 <= a.speed <= 16 or (a.count is not None and a.count < 1):
        p.error("invalid count or speed")
    raise SystemExit(
        0
        if evaluate(a.split, a.count or (840 if a.split == "val" else 60), a.workers, a.show, a.speed)
        else 1
    )
