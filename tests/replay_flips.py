"""Check joint excursions in user-selected quiet intervals of a paired recording."""
import argparse
import json
from pathlib import Path

import numpy as np

from nodes.retarget.main import CLOCK, mono
from nodes.retarget.mapper import ALGORITHMS, Mapper
from scripts.evaluate_skeleton import timed_samples
from tests.retarget_sim_test import simulation


def commands(frames, algorithm="classic"):
    mapper = Mapper("config/retarget/aviator.yaml", algorithm)
    for t, msg in frames:
        result = mapper.process(msg, msg["sample_mono_us"]+25000, "replay")
        if result is not None:
            for side, solver in mapper.sides.items():
                state = result["tracking"][side]
                yield side, [t, state["arm"], *np.degrees(solver.arm.q)]


def measured(frames, algorithm="classic", ticks=None, snapshots=None):
    video = [t for t, _ in frames]
    stamps = np.array([msg["sample_mono_us"] for _, msg in frames])
    offsets = stamps-stamps[0]
    if np.any(np.diff(offsets) <= 0):
        raise ValueError("Replay requires a single increasing monotonic clock")
    with simulation("build/bin/aviator_bus", "build/bin/simulation", int(offsets[-1]/1e6)+20, algorithm) as (src, states, read):
        start = mono()+250000
        last = 0
        for offset, (_, msg) in zip(offsets, frames):
            stamp = start+int(offset)
            while mono() < stamp+25000:
                read(2)
                feedback = states[b"arm.state"]
                if snapshots is not None:
                    hand = states[b"hand.state"]
                    ts = feedback["sample_mono_us"]
                    if ts >= start and hand["sample_mono_us"] == ts and (not snapshots or snapshots[-1][0] < ts):
                        snapshots.append((ts, np.interp(ts-start, offsets, video), feedback, hand))
                cmd = states.get(b"retarget.joints")
                if ticks is not None and cmd and (not ticks or ticks[-1][1] != cmd["sequence"]):
                    t = np.interp(cmd["map_ready_us"]-start, offsets, video)
                    ticks.append((t, cmd["sequence"], cmd["map_ready_us"], cmd.get("feedback_used", False),
                                  cmd.get("collision_hold", False), cmd["sample_mono_us"]))
                when = feedback["sample_mono_us"]
                if last == when or when < start:
                    continue
                last = when
                t = np.interp(when-start, offsets, video)
                for side, arm in feedback["arms"].items():
                    yield side, [t, arm["status"] == "ACTIVE", *np.degrees(arm["joint_position"]),
                                 arm.get("wrist_center_m", [0, np.nan])[1]]
            payload = dict(msg, clock_id=CLOCK, sample_mono_us=stamp)
            src.send_multipart([b"camera.skeleton", json.dumps(payload).encode()])


def report(rows, window, still, strict=False):
    side, start, end = window
    start, end = float(start), float(end)
    data = np.array([row for row in rows[side] if start <= row[0] <= end])
    if len(data) < 3 or max(np.diff(np.r_[start, data[:, 0], end])) >= .2:
        raise ValueError(f"Insufficient coverage of {side} {start}-{end}s")
    t, active, q = data[:, 0], data[:, 1], data[:, 2:9]
    span = np.ptp(q, axis=0)
    # Keep unwrapped physical joint readings, including moves across hard stops.
    peak = max(np.ptp(q[i:j, :3], axis=0).max()
               for i, j in enumerate(np.searchsorted(t, t+1, side="right")))
    print(f"{side} {start:g}-{end:g}s  active {active.mean():.2%}  "
          f"1s shoulder {peak:.2f} deg  spans {np.round(span, 2)} deg")
    if strict and still:
        return active.mean() >= .98 and span.max() < 2
    return active.mean() >= .98 and peak <= 10 and span.max() <= (3 if still else 45)


def crossing(rows, interval):
    start, end = interval
    left, right = (np.array(rows[k]) for k in ("left", "right"))
    mask = (left[:, 0] >= start) & (left[:, 0] <= end)
    t = left[mask, 0]
    if not len(t) or max(np.diff(np.r_[start, t, end])) >= .2:
        raise ValueError("Incomplete crossing window")
    active = (left[mask, 1] == 1) & (right[mask, 1] == 1)
    dy = left[mask, -1]-right[mask, -1]
    reverse = (dy < 0) & active
    print(f"cross {start:g}-{end:g}s  active {active.mean():.2%}  "
          f"active and crossed {reverse.mean():.2%}  median signed gap {np.median(dy)*1000:.1f} mm")
    return reverse.mean() >= .90


def audit(snapshots, intervals):
    # Run after the timed replay. Reconstruct the mimic positions from the
    # six measured hand channels. These are quantized observations.
    c = Mapper("config/retarget/aviator.yaml", "horizon").controller
    robot = c.robot
    n = 0
    violations = np.zeros(2, int)
    worst = {}
    for stamp, t, arm, hand in snapshots:
        if not any(float(w[-2]) <= t <= float(w[-1]) for w in intervals):
            continue
        c.feedback.update(arm=arm, hand=hand)
        gaps = robot.near(c.measure(stamp))
        n += 1
        touched = set()
        for k, gap in gaps.items():
            clearance = gap+robot.margin[k]
            if clearance < 0:
                touched.add(int(robot.same[k]))
                worst[k] = min(worst.get(k, (0., t)), (clearance, t))
        for side in touched:
            violations[side] += 1
    if not n:
        raise ValueError("No matched feedback for collision audit")
    print(f"Matched snapshots {n}, overlapping hulls across arms / same arm {violations.tolist()}")
    for k in sorted(worst, key=worst.get)[:6]:
        names = [robot.model.geom(g).name for g in (robot.a[k], robot.b[k])]
        d, t = worst[k]
        print(f"  {t:.3f}s {names} {d*1000:.3f} mm")
    return not worst


def run(args):
    frames = list(timed_samples(args.frames, "zed2i"))
    if not frames:
        raise ValueError("No operator skeletons")
    rows = {"left": [], "right": []}
    if args.simulate:
        end = max([float(w[-1]) for w in args.window+args.still+args.cross])
        frames = [(t, msg) for t, msg in frames if t <= end+.5]
    ticks = []
    snapshots = [] if args.audit else None
    stream = measured(frames, args.algorithm, ticks, snapshots) if args.simulate else commands(frames, args.algorithm)
    for side, row in stream:
        rows[side].append(row)
    print("MuJoCo feedback" if args.simulate else "Mapped commands")
    checks = [report(rows, w, False) for w in args.window]
    checks.extend(report(rows, w, True, args.algorithm == "horizon") for w in args.still)
    checks.extend(crossing(rows, w) for w in args.cross)
    if len(ticks) > 1:
        a = np.array(ticks)
        dt = np.diff(a[:, 2])*.001
        print(f"Observed {1000/dt.mean():.2f} Hz, period P50/P95 {np.percentile(dt, [50,95]).round(2)} ms, "
              f"feedback {a[:,3].mean():.2%}, collision intervention {a[:,4].mean():.2%}, "
              f"{len(set(a[:,5]))} source frames, {len(a)} commands")
    if args.audit:
        checks.append(audit(snapshots, args.still+args.window+args.cross))
    if not all(checks):
        raise SystemExit("Motion or tracking thresholds exceeded")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("--algorithm", choices=ALGORITHMS, default="classic")
    parser.add_argument("--audit", action="store_true", help="check for overlapping convex hulls in feedback")
    parser.add_argument("--simulate", action="store_true", help="replay in real time in isolated headless MuJoCo")
    for flag in ("--window", "--still"):
        parser.add_argument(flag, nargs=3, metavar=("SIDE", "START_S", "END_S"), action="append", default=[])
    parser.add_argument("--cross", nargs=2, type=float, action="append", default=[],
                        metavar=("START_S", "END_S"), help="require reversed wrist order on 90%% of feedback samples")
    args = parser.parse_args()
    if (args.cross or args.audit or args.algorithm == "horizon") and not args.simulate:
        parser.error("Use --simulate to measure asynchronous control or crossing")
    if not args.window and not args.still and not args.cross:
        parser.error("provide at least one --window, --cross or --still interval")
    run(args)
