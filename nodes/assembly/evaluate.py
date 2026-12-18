"""Evaluate actual simulated tool traces, never expert action similarity."""

import argparse
import hashlib
import json
import multiprocessing
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import zip_longest
from pathlib import Path

import numpy as np

from .arm import Arm
from .data import digest, manifest, prefix
from .policy import predict
from .scenes import TASKS, direction, pitch


def score(s, trace):
    """Ideal rigid geometry. Reject interference instead of simulating contact recovery."""
    xyz, axes, turns = trace[:, :3], trace[:, 3:6], trace[:, 6]
    n = direction(np.tan(np.radians(s["angles"])))
    d = s["diameter"]
    threaded = s["task"] == "thread"
    target_turns = 4 + d / 8 if threaded else 0.0
    target_depth = pitch(d) * target_turns if threaded else d
    delta = xyz - np.array(s["bore"])
    depth = -(delta @ n)
    cosine = axes @ n
    if len(trace) < 2 or not np.isfinite(trace).all() or np.min(cosine) <= 0 or depth[-1] <= 0:
        return {"success": False, "reason": "no engagement"}
    theta = np.arccos(np.clip(cosine, -1, 1))
    engaged = depth + d / 2 * np.sin(theta) >= 0.0
    # Extremes of the centre line within the bore are at the tip and mouth.
    tip = delta + depth[:, None] * n
    mouth = delta + (depth / cosine)[:, None] * axes
    eccentricity = np.maximum(np.linalg.norm(tip, axis=1), np.linalg.norm(mouth, axis=1))
    required = eccentricity + d / 2 * (1 / cosine - 1)
    lead_error = np.zeros_like(depth)
    if threaded:
        lead_error = abs(np.maximum(depth, 0.0) - turns * pitch(d))
        # Same triangular flank slope as the renderer, including tilt across a radius.
        required += (0.49 * 2.8) * (lead_error + d / 2 * np.tan(theta))
    gap = 0.34 if threaded else 0.48
    margin = gap - required[engaged].max()
    angle = np.degrees(theta[engaged].max())
    checks = [
        (depth[0] <= 0.0, "initial overlap"),
        (angle <= 1.0, "angle"),
        (margin >= 0.0, "interference"),
        (np.min(np.diff(depth[engaged])) >= -0.005, "withdrawal"),
        (abs(depth[-1] - target_depth) <= 0.25, "depth"),
        (abs(turns[-1] - target_turns) <= 0.08, "turns"),
        (np.min(np.diff(turns)) >= -0.0001, "reverse"),
    ]
    failure = next((reason for ok, reason in checks if not ok), "")
    return {
        "success": not failure,
        "reason": failure,
        "depth_mm": depth[-1],
        "depth_error_mm": abs(depth[-1] - target_depth),
        "turns": turns[-1],
        "axis_deg": angle,
        "eccentricity_mm": eccentricity[engaged].max(),
        "lead_error_mm": lead_error[engaged].max(),
        "clearance_left_mm": margin,
    }


def audit(root, split):
    sets = ["train"] + (["dev"] if split == "val" and (root / "dev").exists() else []) + [split]
    keys = ["id", "sha256", "prefix_sha256", "diameter", "offset", "angles", "start", "bore"]
    previous = {k: set() for k in keys}
    counts = {}
    for name in sets:
        rows = manifest(root, name)
        counts[name] = len(rows)
        for k in keys:
            values = {str(v) for r in rows for v in (r[k] if k == "angles" else [r[k]])}
            if k in ("id", "sha256", "prefix_sha256") and len(values) != len(rows):
                raise ValueError(f"Duplicate {name} {k}")
            if previous[k] & values:
                raise ValueError(f"Overlapping {name} {k}")
            previous[k].update(values)
    with np.load(root / "policy.npz") as policy:
        if str(policy["training_manifest"]) != digest(root / "train/manifest.json"):
            raise ValueError("Model training provenance mismatch")
    return {"counts": counts, "disjoint": keys}


def initialize(root):
    global robot, policy
    robot = Arm()
    with np.load(root / "policy.npz") as weights:
        policy = dict(weights)


def episode(job, on_step=None):
    folder, row = job
    path = folder / (row["id"] + ".mp4")
    frames = prefix(path)
    if (
        digest(path) != row["sha256"]
        or hashlib.sha256(b"".join(frames)).hexdigest() != row["prefix_sha256"]
    ):
        raise ValueError(f"Modified input {path}")
    record = {k: row[k] for k in ("id", "task", "diameter", "angles", "offset")}
    try:
        actions = predict(policy, row["task"], frames)
        trace, _, _ = robot.execute(np.array(row["start"]), actions, on_step)
        result = score(row, trace)
    except ValueError as e:
        result = {"success": False, "reason": str(e)}
    return {**record, **result}


def stats(rows):
    k = sum(r["success"] for r in rows)
    n = len(rows)
    p = k / n
    z = 1.96
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {
        "successes": k,
        "total": n,
        "rate": p,
        "wilson95": [center - half, min(1.0, center + half)],
        "failures": Counter(r["reason"] for r in rows if not r["success"]),
    }


def run(root, split, rows, workers, show, speed):
    records = {}
    if show:
        from .viewer import Viewer

        initialize(root)
        viewer = Viewer(robot, len(rows), speed)
        try:
            groups = [[r for r in rows if r["task"] == task] for task in TASKS]
            for pair in zip_longest(*groups):
                for row in pair:
                    if row is None or viewer.bulk:
                        continue
                    viewer.begin(row, len(records) + 1)
                    result = episode((root / split, row), viewer.step)
                    records[row["id"]] = result
                    viewer.end(result)
                    print(len(records), row["id"], result["reason"] or "PASS", flush=True)
        finally:
            viewer.close()
    jobs = [(root / split, r) for r in rows if r["id"] not in records]
    if jobs:
        # Never fork threads and GL contexts inherited from a closed display.
        ctx = multiprocessing.get_context("spawn") if show else None
        with ProcessPoolExecutor(
            workers, initializer=initialize, initargs=(root,), mp_context=ctx
        ) as pool:
            for result in pool.map(episode, jobs, chunksize=4):
                records[result["id"]] = result
    return [records[r["id"]] for r in rows]


def evaluate(root, split, workers, show=False, speed=1.0):
    summary = audit(root, split)
    summary["policy_sha256"] = digest(root / "policy.npz")
    rows = manifest(root, split)
    records = run(root, split, rows, workers, show, speed)
    for task in TASKS:
        group = [r for r in records if r["task"] == task]
        summary[task] = stats(group)
        result = summary[task]
        print(
            f"{task}   {result['successes']}/{result['total']}   {result['rate']:.2%}   "
            f"95% CI [{result['wilson95'][0]:.2%}, {result['wilson95'][1]:.2%}]   "
            f"failures={dict(result['failures'])}"
        )
        for key in ("diameter", "offset", "angles"):

            def value(r, field=key):
                return max(map(abs, r[field])) if field == "angles" else r[field]

            summary[task][key] = {
                str(v): stats([r for r in group if value(r) == v])
                for v in sorted(set(map(value, group)))
            }
    (root / f"{split}-results.json").write_text(json.dumps(records, indent=2, allow_nan=False))
    (root / f"{split}-summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return all(summary[t]["rate"] > 0.90 for t in TASKS)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=["dev", "val"])
    p.add_argument("--workers", type=int, default=10)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--show", dest="show", action="store_true", help="打开实时仿真窗口，桌面交互终端默认开启"
    )
    mode.add_argument("--headless", dest="show", action="store_false", help="无窗口并行验证")
    p.set_defaults(
        show=bool(sys.stdout.isatty() and (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")))
    )
    p.add_argument("--speed", type=float, default=1.0, help="窗口播放速度，0.25 到 32 倍")
    args = p.parse_args()
    if not 0.25 <= args.speed <= 32:
        p.error("--speed must be between 0.25 and 32")
    raise SystemExit(0 if evaluate(args.root, args.split, args.workers, args.show, args.speed) else 1)
