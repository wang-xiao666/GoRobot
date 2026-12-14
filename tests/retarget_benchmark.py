"""Measure retarget output without storing images or publishing commands.

    .venv/bin/python -m tests.retarget_benchmark
    ./scripts/zed2i.sh --backend sdk --no-publish --frames 360 --json |
        .venv/bin/python -m tests.retarget_benchmark --stdin
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np

from nodes.retarget.demo import skeleton
from nodes.retarget.main import CLOCK, mono
from nodes.retarget.mapper import Mapper

PROFILE = Path(__file__).resolve().parents[1] / "config/retarget/aviator.yaml"


def stationary(hz):
    """Fixed pose plus independent per-axis 4 mm body and 0.65 mm hand noise."""
    mapper = Mapper(PROFILE)
    rng = np.random.default_rng(713)
    samples = {"arm": [], "hand": []}
    for i in range(1, hz*12+1):
        t = round(i*1e6/hz)
        msg = skeleton(43, t, CLOCK)
        msg["sequence"] = i
        for point in msg["pose"][11:17]:
            point.update(camera_m=np.array(point["camera_m"])+rng.normal(0, .004, 3), depth_quality=.9)
        for hand in msg["hands"]:
            for p in hand["landmarks"]:
                p["model_m"] = np.array(p["model_m"])+rng.normal(0, .00065, 3)
        result = mapper.process(msg, t, CLOCK)
        if i <= hz*2:
            continue
        for group in samples:
            if not all(s[group] for s in result["tracking"].values()):
                raise RuntimeError("Cannot score jitter while a group is on hold")
            samples[group].append(np.concatenate([getattr(s, group).q for s in mapper.sides.values()]))
    for group, values in samples.items():
        degrees = np.rad2deg(np.array(values))
        jitter = np.sqrt(np.var(degrees, axis=0).mean())
        step = np.sqrt(np.mean(np.diff(degrees, axis=0)**2))
        print(f"{hz} Hz  {group}  RMS std {jitter:.4f} deg  RMS step {step:.4f} deg")


def live():
    mapper = Mapper(PROFILE)
    count = Counter()
    stamps, ages, cost = [], [], []
    for line in sys.stdin:
        if not line.startswith("{"):
            continue
        msg = json.loads(line)
        now = mono()
        stamps.append(msg["sample_mono_us"])
        ages.append((now-stamps[-1])/1000)
        count["hands_detected"] += len(msg["hands"])
        start = time.perf_counter()
        result = mapper.process(msg, now, CLOCK)
        cost.append((time.perf_counter()-start)*1000)
        if result is None:
            count["rejected_frames"] += 1
            continue
        for side, state in result["tracking"].items():
            count[side+"_arm"] += state["arm"]
            count[side+"_hand"] += state["hand"]
            count[state["source"] if state["arm"] else state.get("reason", state["status"])] += 1
            if not state["hand"]:
                count[state["hand_status"]] += 1
    if len(stamps) < 2:
        raise SystemExit("Missing live camera frames")
    print(f"{len(stamps)} frames  {1e6/np.mean(np.diff(stamps)):.2f} fps")
    for label, values in (("received age", ages), ("mapping", cost)):
        print(label, "P50/P95 ms", np.round(np.percentile(values, [50, 95]), 2))
    print(dict(count))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stdin", action="store_true", help="Consume local live camera JSON lines")
    if parser.parse_args().stdin:
        live()
    else:
        for frequency in (15, 30):
            stationary(frequency)
