"""Closed-loop trials on disjoint development and validation geometry."""

import argparse
import hashlib
import json
import multiprocessing as mp
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path

from nodes.bimanual.evaluate import TASKS, cases
from nodes.bimanual.rig import Robot

from .actor import WEIGHTS, Imitation
from .camera import Cameras
from .run import trial

OUT = Path("build/eyes")
SEED = 83517026
DEV_SEED = 46805319


def scenes(split, count, seed=None):
    if seed is None:
        seed = SEED if split == "val" else DEV_SEED
    # Two visually different workpieces are tested at each identical placement.
    samples = cases(split, count, seed=seed)
    for _ in range(count):
        scene = next(samples)
        for key in TASKS:
            yield replace(scene, task=key)


def initialize():
    global robot, sensors, weights
    robot = Robot(optical=True)
    sensors = Cameras(robot)
    weights = Imitation()


def worker(scene):
    row = trial(robot, sensors, scene, weights)
    return {"scene": asdict(scene), **row}


def wilson(passed, total):
    z = 1.959963984540054
    center = (passed + z**2 / 2) / (total + z**2)
    radius = z * (passed * (1 - passed / total) + z**2 / 4) ** 0.5 / (total + z**2)
    return [max(0.0, center - radius), min(1.0, center + radius)]


def report(results, seed):
    summary = {
        "seed": seed,
        "model_sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
    }
    for kind in TASKS:
        group = [r for r in results if r["scene"]["task"] == kind]
        passed = sum(row["success"] for row in group)
        summary[kind] = {
            "success": passed,
            "total": len(group),
            "rate": passed / len(group),
            "wilson95": wilson(passed, len(group)),
            "recognition": sum(r["selected"] == kind for r in group),
            "failures": dict(Counter(r["reason"] for r in group if not r["success"])),
        }
    return summary


def evaluate(split, count, workers, out, seed, show=False, speed=2.0):
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    rows = []
    samples = scenes(split, count, seed)
    partial = out / (split + ".partial")
    with ExitStack() as stack:
        f = stack.enter_context(partial.open("w"))
        if show:
            from .live import visible

            stream = visible(list(samples), speed)
            stack.callback(stream.close)
        else:
            pool = stack.enter_context(
                ProcessPoolExecutor(
                    workers, initializer=initialize, mp_context=mp.get_context("spawn")
                )
            )
            stream = pool.map(worker, samples)
        for row in stream:
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
            rows.append(row)
            if len(rows) % 20 == 0:
                print(
                    len(rows),
                    round(time.monotonic() - started, 1),
                    report(rows, seed)["thread"],
                    flush=True,
                )
    if len(rows) != 2 * count:
        print("Stopped before completion. Partial results saved in", partial)
        return False
    partial.replace(out / (split + ".jsonl"))
    summary = report(rows, seed)
    print(summary, flush=True)
    (out / (split + "-summary.json")).write_text(json.dumps(summary, indent=2))
    return all(summary[k]["rate"] > 0.9 for k in TASKS)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["dev", "val"], default="val", nargs="?")
    p.add_argument("--count", type=int)
    p.add_argument("--show", action="store_true")
    p.add_argument("--speed", type=float, default=2.0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    if a.seed is None:
        a.seed = SEED if a.split == "val" else DEV_SEED
    if a.speed <= 0 or a.workers < 1 or (a.count is not None and a.count < 1):
        p.error("invalid workers or count")
    raise SystemExit(
        0
        if evaluate(
            a.split,
            a.count or (840 if a.split == "val" else 60),
            a.workers,
            a.out,
            a.seed,
            a.show,
            a.speed,
        )
        else 1
    )
