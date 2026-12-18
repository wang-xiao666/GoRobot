"""Calibrated rig. Lengths in mm, positive z points out of the bore."""

import numpy as np

# x, y, z, dx/dz, dy/dz, spindle revolutions (clockwise)
OBS = 5
FPS = 15
SIDE = 448
FIELD = 112.0
CENTER = 17.0
TASKS = ("shaft", "thread")
# Disjoint grids, including development. Validation includes unseen intermediate and out-of-range values.
GRIDS = {
    "train": ((8, 10, 12, 14, 16), (-14, -10, -6, -2, 2, 6, 10, 14), (8, 14, 20, 26)),
    "dev": ((9.5, 13.5), (-11, -3, 5, 13), (11, 23)),
    "val": ((7, 9, 11, 13, 15, 16.5), (-16, -12, -8, -4, 0, 4, 8, 12, 16), (10, 13, 17, 19, 22, 25, 28)),
}


def scenes(split, task, count, seed):
    sizes, angles, offsets = GRIDS[split]
    rng = np.random.default_rng([seed, list(GRIDS).index(split), TASKS.index(task)])
    pairs = [(d, o) for d in sizes for o in offsets]
    for i in range(count):
        if i % len(pairs) == 0:
            rng.shuffle(pairs)
        d, offset = pairs[i % len(pairs)]
        angle, tilt = rng.choice(angles, size=2)
        az = rng.uniform(0, np.pi * 2)
        start = [
            offset * np.cos(az),
            offset * np.sin(az),
            rng.uniform(18, 25),
            *np.tan(np.radians(rng.choice(angles, size=2))),
            0.0,
        ]
        yield {
            "id": f"{split}-{task}-{seed}-{i:05}",
            "task": task,
            "diameter": d,
            "offset": offset,
            "angles": [int(angle), int(tilt)],
            "start": start,
            "bore": [*rng.uniform(-8, 8, size=2), rng.uniform(-2, 2)],
            "scan": rng.uniform(-2, 2, size=3).tolist(),
            "light": rng.uniform(-1, 1),
        }


def direction(slope):
    v = np.r_[slope, 1.0]
    return v / np.linalg.norm(v)


def pitch(d):
    return 0.1 * d + 0.8


def observation(s):
    return np.array(s["start"]) + np.linspace(-1, 0, OBS)[:, None] * np.r_[s["scan"], 0.0, 0.0, 0.0]


def expert(s):
    """Three absolute key poses. Interpolate into paired RGB/action demonstrations."""
    slope = np.tan(np.radians(s["angles"]))
    axis = direction(slope)
    d = s["diameter"]
    turns = 4 + d / 8 if s["task"] == "thread" else 0.0
    depth = pitch(d) * turns if turns else d
    return np.array(
        [
            np.r_[s["bore"] + axis * h, slope, spin]
            for h, spin in ((5.0, 0.0), (0.0, 0.0), (-depth, turns))
        ]
    )


def motion(start, goals, steps=(12, 5, 36)):
    frames = []
    for goal, n in zip(goals, steps):
        t = np.arange(1, n + 1)[:, None] / n
        frames.extend(start + t * t * (3 - 2 * t) * (goal - start))
        start = goal
    return np.array(frames)
