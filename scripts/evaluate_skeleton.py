"""Replay a paired recording and hide joints for three consecutive source frames."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import yaml

from nodes.retarget.skeleton import HumanSkeleton


def timed_samples(path, camera):
    last = None
    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            operator = record.get("operator")
            if not operator:
                continue
            data = operator["camera"]
            key = data["session_id"], data["sequence"]
            if key == last:
                continue
            last = key
            pose = [{} for _ in range(33)]
            if data.get("arm_points"):
                pose[11:17] = data["arm_points"]
            if data.get("hip_points"):
                pose[23:25] = data["hip_points"]
            if not data.get("arm_lengths_m"):
                data.pop("arm_lengths_m", None)
            msg = dict(data, msg_type="CameraSkeleton", version="1.0", publisher_id="zed2i",
                       camera_id=camera, clock_id="replay", valid=data["status"] == "TRACKING", pose=pose)
            yield record["t_ms"] / 1000, msg


def evaluate(path, profile):
    reference = HumanSkeleton(profile)
    errors = {"wrist": [], "elbow+wrist": []}
    eligible = predicted = held = 0
    original = {}
    for i, (_, msg) in enumerate(timed_samples(path, reference.camera)):
        now = msg["sample_mono_us"]+25000
        frame = reference.process(msg, now, "replay")
        if frame is None:
            original.clear()
            continue
        predicted += sum(a.sample_us > 0 and a.state.get("fit") == "PREDICTED" for a in frame.arms.values())
        held += sum(not a.sample_us for a in frame.arms.values())
        # Branch from the same accepted history for each gap. Only score
        # windows that have usable depth on all three unmasked frames.
        phase = i % 25
        if phase == 0:
            original = {k: a for k, a in frame.arms.items()
                        if a.sample_us and a.observation.source != "PREDICTED"}
            tests = {name: deepcopy(reference) for name in errors}
        if not original or not 1 <= phase <= 3:
            continue
        for key, arm in frame.arms.items():
            if not arm.sample_us or arm.observation.source != "DEPTH" or arm.state.get("fit", "RAW") != "RAW":
                original.pop(key, None)
        if phase == 3:
            eligible += len(original)
        for name, model in tests.items():
            pose = msg["pose"].copy()
            for j in ((15, 16) if name == "wrist" else (13, 14, 15, 16)):
                pose[j] = {}
            masked = model.process(dict(msg, pose=pose), now, "replay")
            if phase != 3 or masked is None:
                continue
            for key, first in original.items():
                last = masked.arms[key]
                if last.sample_us != first.sample_us:
                    continue
                wrist = frame.arms[key].observation.body[0]
                errors[name].append([1000*np.linalg.norm(a.observation.body[0]-wrist)
                                     for a in (first, last)] + [(model.stamp-first.sample_us)/1000])
    print(f"Original per-arm counts: predicted={predicted}, inactive={held}")
    print("Masked vs unmasked output. Columns: hold mm, prediction mm, gap ms")
    for name, rows in errors.items():
        print(f"{name}: {len(rows)}/{eligible} windows predicted")
        if rows:
            print("median, p95", np.round(np.percentile(rows, [50, 95], axis=0), 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path, help="recordings/<session>/frames.jsonl")
    parser.add_argument("--profile", type=Path, default=Path("config/retarget/aviator.yaml"))
    args = parser.parse_args()
    evaluate(args.frames, yaml.safe_load(args.profile.read_text()))
