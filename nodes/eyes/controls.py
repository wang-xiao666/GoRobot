"""Paired sensor and model interventions, development scenes only."""

import argparse
import json
from collections import Counter

import numpy as np

from nodes.bimanual.rig import Robot

from .actor import Imitation
from .camera import Cameras
from .evaluate import OUT, scenes
from .run import trial


def intervention(mode):
    first = None

    def edit(frames, n):
        nonlocal first
        if mode == "blank" or (mode == "shutter" and n >= 3):
            return [np.zeros_like(f) for f in frames]
        if mode == "freeze":
            if first is None:
                first = [f.copy() for f in frames]
            return first
        return frames

    return edit


def compare(count):
    r = Robot(optical=True)
    cameras = Cameras(r)
    rows = []
    try:
        for mode in ("normal", "blank", "shutter", "freeze", "no_field", "analytic"):
            model = Imitation()
            if mode == "no_field":
                model.field = np.zeros((2, 2))
            if mode == "analytic":
                # Replace ALL learned parameters with a smooth deterministic
                # interpolator and a fixed 0.6 rad ratchet stroke.
                t = np.linspace(0, 1, 1001)
                model.curves = {k: t * t * (3 - 2 * t) for k in model.curves}
                model.swing = 0.6
                model.align = lambda sep, p: sep * (1 - p)
            totals = Counter()
            for i, s in enumerate(scenes("dev", count)):
                row = trial(r, cameras, s, model, filter_frame=intervention(mode))
                totals[s.task, row["reason"]] += 1
                rows.append(dict(mode=mode, pair=i // 2, task=s.task, **row))
            print(mode, totals, flush=True)
    finally:
        cameras.close()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "controls.json").write_text(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=6)
    compare(p.parse_args().count)
