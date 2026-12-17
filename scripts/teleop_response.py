"""Measure command-to-MuJoCo response with deterministic simulation time."""
import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from nodes.retarget.mapper import ALGORITHMS, Mapper
from scripts.evaluate_skeleton import timed_samples

SIDES = ("left", "right")


def recorded(path):
    last = 0
    ready, durations = {}, []
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            operator = row.get("operator") or {}
            frame = operator.get("camera") or {}
            if frame.get("vision_ready_us"):
                ready[frame["sample_mono_us"]] = frame["vision_ready_us"]
            cmd = operator.get("command")
            if not cmd or not cmd.get("positions") or cmd["sample_mono_us"] <= last:
                continue
            last = cmd["sample_mono_us"]
            if last in ready and cmd.get("map_received_us") and cmd.get("map_ready_us"):
                stamps = [last, ready[last], cmd["map_received_us"], cmd["map_ready_us"]]
                if stamps == sorted(stamps):
                    durations.append([*np.diff(stamps), stamps[-1]-last])
            yield row["t_ms"]/1000, cmd
    if durations:
        print("Matched vision / transport / mapping / total ms P50 P95", len(durations))
        print(np.round(np.percentile(durations, (50, 95), axis=0)/1000, 2))


def simulate(binary, mapper, rows, feedforward=True):
    lines = []
    for _, cmd in rows:
        valid = any(s["arm"] or s["hand"] for s in cmd["tracking"].values())
        lines.append(json.dumps(dict(cmd, valid=valid, robot_id=mapper.robot,
                                     motion_limits=mapper.limits), allow_nan=False))
    command = [binary, "models/mjcf/aviator.xml"]
    if not feedforward:
        command.append("--no-feedforward")
    run = subprocess.run(command, input="\n".join(lines),
                         text=True, check=True, stdout=subprocess.PIPE)
    return [json.loads(line) for line in run.stdout.splitlines()]


def sweep(binary, mapper, hz, feedforward):
    home = {s.prefix+n: q for s in mapper.sides.values() for drive in (s.arm, s.hand)
            for n, q in zip(drive.names, drive.q)}
    joint = mapper.sides["left"].arm.names[3]
    rows, tests = [], []
    for freq in (1, 2, 2.5, 3, 4):
        # One second of settling, then two seconds of complete cycles.
        start = len(rows)
        for j in range(3*hz):
            stamp = 1000000 + round(len(rows)*1e6/hz)
            phase = 2*np.pi*freq*j/hz
            tracking = {k: dict(arm=True, hand=False, arm_sample_us=stamp, fit="RAW",
                                source="DEPTH", directed_motion=True) for k in SIDES}
            positions = dict(home)
            positions[joint] += np.radians(3)*np.sin(phase)
            rows.append((phase, dict(positions=positions, sample_mono_us=stamp, tracking=tracking)))
        tests.append((freq, slice(start+hz, len(rows))))
    feedback = simulate(binary, mapper, rows, feedforward)
    for f, ix in tests:
        phase = np.array([p for p, _ in rows[ix]])
        angle = [a["left"]["joint_position"][3] for a in feedback[ix]]
        a, b, _ = np.linalg.lstsq(np.stack((np.sin(phase), np.cos(phase),
                                           np.ones_like(phase)), axis=1), angle, rcond=None)[0]
        gain = 20*np.log10(np.hypot(a, b)/np.radians(3))
        delay = -np.arctan2(b, a)*1000/(2*np.pi*f)
        print(f"{hz} Hz input, {f} Hz elbow: {gain:+.2f} dB, phase delay {delay:.1f} ms")


def remap_rows(mapper, path):
    rows, costs, qp, lead = [], [], [], []
    active = np.zeros(2, int)
    for t, msg in timed_samples(path, mapper.camera):
        stamp = msg["sample_mono_us"]
        start = time.perf_counter()
        cmd = mapper.process(msg, stamp+25000, "replay")
        costs.append(1000*(time.perf_counter()-start))
        if cmd:
            rows.append((t, dict(cmd, sample_mono_us=stamp)))
            for state in cmd["tracking"].values():
                active += [state["arm"], state["hand"]]
                lead.extend(v for v in state.get("lead_ms", []) if v)
            left = cmd["tracking"]["left"]
            if left.get("pair_qp"):
                qp.append([*left["pair_error_mm"], *left["pair_error_deg"]])
    print(mapper.algorithm, "mapping ms p50/p95", np.round(np.percentile(costs, [50, 95]), 2),
          "active arm/hand", active, "segments with lead", len(lead))
    if qp:
        print("Accepted QP frames", len(qp), "mean before/after mm and deg", np.round(np.mean(qp, axis=0), 2))
    return rows


def report(binary, mapper, path, still, remap, feedforward):
    if remap:
        rows = remap_rows(mapper, path)
    else:
        rows = list(recorded(path))
    # A different estimator changes the targets themselves. Compare feedback
    # to the same reference trajectory in every run, not to a moving target.
    reference = rows
    if remap and mapper.algorithm != "classic":
        reference = remap_rows(Mapper("config/retarget/aviator.yaml"), path)
        if [c["sample_mono_us"] for _, c in reference] != [c["sample_mono_us"] for _, c in rows]:
            raise ValueError("Inconsistent camera frame selection across algorithms")
    feedback = simulate(binary, mapper, rows, feedforward)
    errors = []
    for (_, cmd), arms in zip(reference, feedback, strict=True):
        pair = cmd["tracking"]
        if all(pair[k]["arm"] and arms[k]["status"] == "ACTIVE" for k in SIDES):
            delta = [np.subtract(pair[k]["wrist_goal_m"], arms[k]["wrist_center_m"]) for k in SIDES]
            errors.append(np.linalg.norm(delta[0]-delta[1])*1000)
    print(path.parent.name, len(rows), "paired", len(errors))
    if errors:
        print(f"relative wrist mm mean {np.mean(errors):.2f} P95 {np.percentile(errors,95):.2f}")
    for side, start, end in still:
        q = [arms[side]["joint_position"] for (t, _), arms in zip(rows, feedback)
             if float(start) <= t <= float(end) and arms[side]["status"] == "ACTIVE"]
        if len(q) < 3:
            raise ValueError(f"Not enough active samples for {side} {start}-{end}")
        print(side, start, end, len(q), "peak-to-peak deg", round(np.degrees(np.ptp(q, axis=0)).max(), 3))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("recording", nargs="*", type=Path)
    cli.add_argument("--no-feedforward", action="store_true")
    cli.add_argument("--remap", action="store_true", help="Recompute targets from recorded skeletons")
    cli.add_argument("--algorithm", choices=ALGORITHMS, default="classic")
    cli.add_argument("--binary", default="build/bin/simulation_replay")
    cli.add_argument("--hz", type=int, choices=(20, 30, 100), default=20)
    cli.add_argument("--still", nargs=3, action="append", default=[])
    args = cli.parse_args()
    if args.algorithm == "horizon":
        cli.error("Asynchronous IK requires simulation feedback. Use tests.replay_flips --simulate")
    if args.algorithm != "classic" and not (args.recording and args.remap):
        cli.error("--algorithm requires recordings and --remap")
    if not args.recording:
        model = Mapper("config/retarget/aviator.yaml")
        sweep(args.binary, model, args.hz, not args.no_feedforward)
    for recording in args.recording:
        model = Mapper("config/retarget/aviator.yaml", args.algorithm)
        report(args.binary, model, recording, args.still, args.remap, not args.no_feedforward)
