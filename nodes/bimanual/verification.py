"""Paired task validation with held-out RGB demonstrations."""

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import cv2

from .check_data import NTB
from .demonstrations import ROOT, WEIGHTS, clip, kit_frames
from .evaluate import TASKS, cases, judge
from .learn import check
from .policy import infer
from .recurrence import GATE
from .rig import Robot
from .task import execute

# All six peg/gear movements on the held-out board. Midpoints of both KIT screw actions.
# Expected tasks are used by the experiment runner only.
NIST_TEST = (20.15, 25.25, 29.21, 32.82, 36.93, 39.8)
KIT_TEST = tuple(
    (i, t)
    for i, pair in enumerate(
        [
            (123, 353),
            (100, 325),
            (141, 347),
            (123, 337),
            (97, 243),
            (119, 330),
            (94, 271),
            (85, 241),
            (141, 336),
            (94, 255),
        ]
    )
    for t in pair
)
SEED = 25480937


def demonstration(idx, root=ROOT):
    if idx < len(NIST_TEST):
        start = NIST_TEST[idx]
        cap = cv2.VideoCapture(str(root / "ntb.mp4"))
        try:
            return f"ntb-{start:g}", list(clip(cap, start, 60))
        finally:
            cap.release()
    take, first = KIT_TEST[idx - len(NIST_TEST)]
    return f"kit2-{take}-{first}", list(kit_frames(root, 2, take, first))


def demonstrations(root=ROOT):
    check(root / "ntb.mp4", NTB)
    for idx in range(len(NIST_TEST) + len(KIT_TEST)):
        yield demonstration(idx, root)


def clip_index(task, i):
    return i % len(NIST_TEST) if task == 0 else len(NIST_TEST) + i % len(KIT_TEST)


def decode():
    policies = []
    records = []
    for name, frames in demonstrations():
        policy = infer(frames)
        digest = hashlib.sha256()
        for frame in frames:
            digest.update(frame)
        records.append(
            {
                "name": name,
                "sha256": digest.hexdigest(),
                "score": policy.score,
                "readiness": policy.readiness,
                "decision": policy.action,
            }
        )
        policies.append(policy)
    return policies, records


def jobs(n, swap=False):
    for i, scene in enumerate(cases("val", n, seed=SEED)):
        if i == n:
            break
        for k, task in enumerate(TASKS):
            yield replace(scene, task=task), clip_index(1 - k if swap else k, i)


def run_trial(robot, scene, policy, watch=None):
    try:
        metrics = execute(robot, scene, policy, watch)
        reason = judge(scene, metrics)
    except ValueError as err:
        reason = str(err)
        metrics = {}
    return dict(
        case=asdict(scene),
        decision=policy.action,
        reason=reason,
        success=not reason,
        **metrics,
    )


def batch(job):
    scene, idx = job
    result = run_trial(arm, scene, policies[idx])
    return dict(clip=idx, **result)


def summarize(rows):
    out = {}
    for task in TASKS:
        group = [row for row in rows if row["case"]["task"] == task]
        passed = sum(r["success"] for r in group)
        out[task] = {
            "success": passed,
            "total": len(group),
            "rate": passed / len(group),
            "failures": Counter(r["reason"] for r in group if not r["success"]),
        }
    return out


def show_trials(inputs, speed):
    from .video import VideoDisplay

    results = []
    display = VideoDisplay(arm, speed)
    try:
        for i, (scene, idx) in enumerate(inputs):
            name, frames = demonstration(idx)
            policy = infer(frames)
            display.prepare(name, frames, policy)
            display.begin(scene, i + 1, len(inputs))
            row = run_trial(arm, scene, policy, display.step)
            display.end(scene, row["reason"])
            results.append(dict(clip=idx, **row))
            print(
                i // 2,
                scene.task,
                name,
                row["decision"],
                row["reason"] or "PASS",
                flush=True,
            )
            if display.quit:
                break
    finally:
        display.close()
    return results


def validate(n, workers, out, show=False, speed=2.0):
    global arm, policies
    policies, records = decode()
    print(
        [(r["name"], round(r["score"], 3), r["decision"]) for r in records], flush=True
    )
    # Same-scene diagnostic. A reach clip has no twist but is not a peg-insertion trial.
    reach_decisions = [infer(kit_frames(ROOT, 2, take, 0)).action for take in range(10)]
    arm = Robot()
    summary = {
        "seed": SEED,
        "model_sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
        "demonstrations": records,
        "kit_reach_decisions": reach_decisions,
        "gate_sha256": hashlib.sha256(GATE.read_bytes()).hexdigest(),
    }
    out.mkdir(exist_ok=True, parents=True)
    (out / "decisions.json").write_text(json.dumps(summary, indent=2))
    with ProcessPoolExecutor(workers) as pool:
        for key, inputs in [("paired", jobs(n)), ("swapped", jobs(min(40, n), True))]:
            inputs = list(inputs)
            rows = []
            if show and key == "paired":
                # Start Linux workers before Qt/EGL, even if the viewer is closed early.
                pool.submit(os.getpid).result()
                rows = show_trials(inputs, speed)
            rows.extend(pool.map(batch, inputs[len(rows) :]))
            (out / f"{key}.json").write_text(json.dumps(rows, allow_nan=False))
            summary[key] = summarize(rows)
            print(key, summary[key], flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return all(t["rate"] > 0.9 for t in summary["paired"].values())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["val"], default="val", nargs="?")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--headless", action="store_false", dest="show")
    mode.add_argument("--show", action="store_true", dest="show")
    p.set_defaults(show=bool(sys.stdout.isatty() and os.getenv("DISPLAY")))
    p.add_argument("--speed", type=float, default=2)
    p.add_argument("--count", type=int, default=840)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--out", type=Path, default=ROOT / "video")
    args = p.parse_args()
    if args.count < 1 or args.workers < 1 or not 0.25 <= args.speed <= 16:
        p.error("invalid count, workers or speed")
    raise SystemExit(
        0 if validate(args.count, args.workers, args.out, args.show, args.speed) else 1
    )
