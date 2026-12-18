"""RGB to wrist and finger targets. This module has no simulation state."""

from dataclasses import dataclass

import numpy as np

from nodes.bimanual.demonstrations import WEIGHTS
from nodes.bimanual.learn import predict

from .vision import inspect_part, measure


@dataclass
class Command:
    phase: str
    xyz: np.ndarray
    axes: np.ndarray
    roll: float
    grip: np.ndarray


class Imitation:
    """Motion primitives fitted to NIST 2017 and KIT subject 1 only."""

    def __init__(self, weights=WEIGHTS):
        with np.load(weights, allow_pickle=False) as w:
            self.curves = {
                k: predict(w[k], np.linspace(0, 1, 1001))
                for k in ("left", "right", "shaft", "thread", "seat", "drive", "return")
            }
            self.field = w["field"]
            self.swing = float(w["swing"])

    def phase(self, name, j, n):
        return self.curves[name][round(1000 * j / n)]

    def align(self, relative, p):
        # A predicted step in the plane normal to the fixture. Re-evaluate
        # the human displacement regression from the remaining lateral error.
        steps = np.clip(-4 * np.log(1 - p * (1 - np.exp(-7.5))), 0, 30)
        count = int(steps)
        return (
            relative
            @ np.linalg.matrix_power(np.eye(2) - self.field, count)
            @ (np.eye(2) - (steps - count) * self.field)
        )


class Actor:
    """The sensor supplied by the caller returns exactly two RGB images."""

    def __init__(self, model):
        self.model = model
        self.samples = 0
        self.turns = 0.0
        self.kind = None
        self.last = None
        self.trace = []
        self.bias = np.zeros((2, 3))
        self.clock = None

    def see(self, read):
        self.last = read()
        self.samples += 1
        if self.kind is None:
            pose = measure(self.last)
            self.kind, self.diameter, self.pitch, self.contrast = inspect_part(
                self.last, pose
            )
            self.base = pose.grips.mean(axis=0)
            self.axes = pose.axes
            self.roll = pose.roll
        else:
            pose = measure(self.last, self.axes)
        local = (pose.grips - self.base) @ self.axes
        if self.clock is not None:
            self.turns += np.angle(np.exp(1j * (pose.roll - self.clock))) / (2 * np.pi)
            self.clock = pose.roll
        self.trace.append([*local.ravel(), pose.roll])
        return local

    def command(self, name, h, roll=0.0, grip=(1.0, 1.0)):
        self.nominal = h.copy()
        return Command(
            name,
            self.base + (h + self.bias) @ self.axes.T,
            self.axes,
            self.roll + roll,
            np.asarray(grip),
        )

    def correct(self, read):
        observed = self.see(read)
        residual = self.nominal - observed
        if np.max(abs(residual)) > 2.0:
            raise ValueError("visual tracking lost")
        self.bias += np.clip(0.93 * residual, -0.22, 0.22)
        return observed

    def actions(self, read):
        model = self.model
        start = self.see(read)
        outward = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
        # First match the measured axis outside the grasp envelope so the
        # open thumb cannot sweep through a displaced grip.
        for j in range(36):
            p = np.array([model.phase(k, j, 35) for k in ("left", "right")])
            yield self.command(
                "reach",
                start + outward * (19.24 + 58 * (1 - p[:, None])),
                grip=(0.0, 0.0),
            )
        self.see(read)
        for j in range(36):
            p = np.array([model.phase(k, j, 35) for k in ("left", "right")])
            yield self.command(
                "reach",
                start + outward * (0.24 + 19 * (1 - p[:, None])),
                grip=(0.0, 0.0),
            )
        # Verify location again before either hand closes.
        if np.max(abs(self.see(read) - start)) > 0.6:
            raise ValueError("tool moved before grip")
        for j in range(1, 76):
            p = np.array([model.phase(k, j, 75) for k in ("left", "right")])
            yield self.command(
                "grip",
                start + outward * (0.24 * np.minimum(1.0, (1 - p[:, None]) * 10)),
                grip=p,
            )
        held = self.correct(read)
        sep = held[0, [0, 2]] - held[1, [0, 2]]
        mid = held[:, [0, 2]].mean(axis=0)
        contact = outward * 176.0  # calibrated distance from grip to tool face, mm
        meet = contact.copy()
        meet[1, 1] -= 5.0
        for j in range(1, 56):
            p = model.phase(self.kind, j, 55)
            h = held + (meet - held) * p
            h[:, [0, 2]] = mid + np.array([[0.5], [-0.5]]) * model.align(sep, p)
            yield self.command("align", h)
            if j in (22, 40, 55):
                self.correct(read)
        contact[:, [0, 2]] = h[:, [0, 2]]
        meet = h.copy()
        for j in range(1, 29):
            h = meet + (contact - meet) * model.phase("seat", j, 28)
            yield self.command("engage", h)
            if j in (10, 20, 28):
                self.correct(read)
        roll = 0.0
        if self.kind == "shaft":
            for j in range(1, 41):
                h = contact.copy()
                h[1, 1] += self.diameter * model.phase("seat", j, 40)
                yield self.command("insert", h)
                if j % 10 == 0:
                    self.correct(read)
        else:
            self.clock = self.trace[-1][-1]
            for _ in range(28):
                start_turn = self.turns
                for j in range(1, 28):
                    roll = model.swing * model.phase("drive", j, 27)
                    h = contact.copy()
                    h[1, 1] += (start_turn + roll / (2 * np.pi)) * self.pitch
                    yield self.command("drive", h, roll)
                    if j in (6, 12, 17, 22, 27):
                        self.correct(read)
                if self.turns >= 2.01:
                    break
                for j in range(1, 28):
                    roll = model.swing * (1 - model.phase("return", j, 27))
                    h = contact.copy()
                    h[1, 1] += self.turns * self.pitch
                    yield self.command("return", h, roll)
                    if j in (6, 12, 17, 22, 27):
                        self.correct(read)
            else:
                raise ValueError("visual rotation timeout")
        for j in range(10):
            yield self.command("hold", h, roll)
            if j == 4:
                self.correct(read)
        self.see(read)
