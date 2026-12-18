"""Demonstration-conditioned motion in the coordinate system of the two grips."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

from .demonstrations import WEIGHTS, feature
from .learn import predict
from .recurrence import evidence


@dataclass
class Sensing:
    center: np.ndarray
    frame: np.ndarray
    start: np.ndarray
    diameter: float
    pitch: float


def observe(robot, diameter, pitch):
    # Ideal pose measurements on the two guide carriages. Use the initial
    # midpoint as coordinate origin. There is no target fixture coordinate.
    mj.mj_forward(robot.m, robot.d)
    bodies = [robot.d.body(name + "_tool") for name in ("left", "right")]
    axes = bodies[0].xmat.reshape(3, 3).copy()
    world = np.round(np.stack([b.xpos for b in bodies]), 5)
    center = world.mean(axis=0)
    return Sensing(center, axes, (world - center) @ axes, diameter, pitch)


@dataclass
class VideoPolicy:
    curves: dict
    field: np.ndarray
    swing: float
    score: float
    readiness: float = 1.0

    @property
    def action(self):
        if self.readiness <= 0:
            return "abstain"
        return "thread" if self.score > 0 else "shaft"

    def lateral(self, start, progress):
        # Roll out short-horizon (hand error -> displacement) regression.
        # Distribute each predicted relative action equally over the wrists.
        xy = start[:, [0, 2]].copy()
        steps = np.clip(-4 * np.log(1 - progress * (1 - np.exp(-7.5))), 0, 30)
        for _ in range(int(steps)):
            change = (xy[0] - xy[1]) @ self.field
            xy += np.array([-0.5, 0.5])[:, None] * change
        change = (xy[0] - xy[1]) @ self.field
        return xy + np.array([-0.5, 0.5])[:, None] * change * (steps - int(steps))


def infer(frames, weights=WEIGHTS):
    # Only decoded frames cross this boundary. Neither case nor label is an input.
    frames = list(frames)
    x = feature(frames)
    with np.load(weights, allow_pickle=False) as w:
        curves = {
            k: predict(w[k], np.linspace(0, 1, 1001))
            for k in ("left", "right", "shaft", "thread", "seat", "drive", "return")
        }
        score = float(np.r_[x, 1] @ w["selector"])
        return VideoPolicy(
            curves, w["field"], float(w["swing"]), score, evidence(frames, score > 0)
        )
