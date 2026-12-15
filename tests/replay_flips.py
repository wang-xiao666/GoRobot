"""Check joint excursions in user-selected quiet intervals of a paired recording."""
import argparse
import json
from pathlib import Path

import numpy as np

from nodes.retarget.main import CLOCK, mono
from nodes.retarget.mapper import Mapper
from scripts.evaluate_skeleton import timed_samples
from tests.retarget_sim_test import simulation


def commands(frames):
    mapper = Mapper("config/retarget/aviator.yaml")
    for t, msg in frames:
        result = mapper.process(msg, msg["sample_mono_us"]+25000, "replay")
        if result is not None:
            for side, solver in mapper.sides.items():
                state = result["tracking"][side]
                yield side, [t, state["arm"], *np.degrees(solver.arm.q)]


def measured(frames):
    video = [t for t, _ in frames]
    stamps = np.array([msg["sample_mono_us"] for _, msg in frames])
    offsets = stamps-stamps[0]
    if np.any(np.diff(offsets) <= 0):
        raise ValueError("Replay requires a single increasing monotonic clock")
    with simulation("build/bin/aviator_bus", "build/bin/simulation", int(offsets[-1]/1e6)+20) as (src, states, read):
        start = mono()+250000
        last = 0
        for offset, (_, msg) in zip(offsets, frames):
            stamp = start+int(offset)
            while mono() < stamp+25000:
                read(2)
                feedback = states[b"arm.state"]
                when = feedback["sample_mono_us"]
                if last == when or when < start:
                    continue
                last = when
                t = np.interp(when-start, offsets, video)
                for side, arm in feedback["arms"].items():
                    yield side, [t, arm["status"] == "ACTIVE", *np.degrees(arm["joint_position"])]
            payload = dict(msg, clock_id=CLOCK, sample_mono_us=stamp)
            src.send_multipart([b"camera.skeleton", json.dumps(payload).encode()])


def report(rows, window, still):
    side, start, end = window
    start, end = float(start), float(end)
    data = np.array([row for row in rows[side] if start <= row[0] <= end])
    if len(data) < 3 or max(np.diff(np.r_[start, data[:, 0], end])) >= .2:
        raise ValueError(f"Insufficient coverage of {side} {start}-{end}s")
    t, active, q = data[:, 0], data[:, 1], data[:, 2:]
    span = np.ptp(q, axis=0)
    # Keep unwrapped physical joint readings, including moves across hard stops.
    peak = max(np.ptp(q[i:j, :3], axis=0).max()
               for i, j in enumerate(np.searchsorted(t, t+1, side="right")))
    print(f"{side} {start:g}-{end:g}s  active {active.mean():.2%}  "
          f"1s shoulder {peak:.2f} deg  spans {np.round(span, 2)} deg")
    return active.mean() >= .98 and peak <= 10 and span.max() <= (3 if still else 45)


def run(args):
    frames = list(timed_samples(args.frames, "zed2i"))
    if not frames:
        raise ValueError("No operator skeletons")
    rows = {"left": [], "right": []}
    for side, row in (measured if args.simulate else commands)(frames):
        rows[side].append(row)
    print("MuJoCo feedback" if args.simulate else "Mapped commands")
    checks = [report(rows, w, False) for w in args.window]
    checks.extend(report(rows, w, True) for w in args.still)
    if not all(checks):
        raise SystemExit("Motion or tracking thresholds exceeded")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("--simulate", action="store_true", help="replay in real time in isolated headless MuJoCo")
    for flag in ("--window", "--still"):
        parser.add_argument(flag, nargs=3, metavar=("SIDE", "START_S", "END_S"), action="append", default=[])
    args = parser.parse_args()
    if not args.window and not args.still:
        parser.error("provide at least one --window or --still interval")
    run(args)
