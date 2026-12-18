"""Plant and IK adapter. Truth is used to form the scene and score, not as policy input."""

import mujoco as mj
import numpy as np

from nodes.bimanual.evaluate import judge
from nodes.bimanual.rig import CLOSE, ROT
from nodes.bimanual.task import START, configure, integrate, rot

from .actor import Actor


def trial(robot, cameras, s, model, watch=None, filter_frame=None):
    configure(robot, s)
    robot.d.qpos[44] = START
    agent = Actor(model)
    ik = mj.MjData(robot.m)
    ik.qpos[:38] = robot.home
    # Same parked configuration for every initial condition.
    parked = robot.solve(
        [
            (np.array([-0.420, sign * 0.31, -0.06]), rot(START * i) @ ROT[i])
            for i, sign in enumerate((1, -1))
        ],
        ik,
        loops=80,
    )
    parked.reshape(2, 19)[:, 7:] = 0.0

    def read():
        frames = cameras.capture(s)
        return filter_frame(frames, agent.samples) if filter_frame else frames

    def commands():
        j = 0
        for target in agent.actions(read):
            total = 370 if agent.kind == "shaft" else 1676
            if j == 0 and watch:
                # Preserve the initial paired exposures even if the very first
                # approach pose is unreachable. These values are display-only.
                watch(agent, robot, s, 0, total, "reach", 0.0, None, None)
            q = robot.solve(
                [
                    (target.xyz[i] * 0.001, target.axes @ rot(target.roll * i) @ ROT[i])
                    for i in range(2)
                ],
                ik,
                loops=80,
            )
            q.reshape(2, 19)[:, 7:] = target.grip[:, None] * CLOSE
            if j == 0:
                for k in range(1, 90):
                    t = k / 90
                    j += 1
                    yield (
                        j,
                        total,
                        "reach",
                        parked + (q - parked) * (t * t * (3 - 2 * t)),
                    )
            j += 1
            yield j, total, target.phase, q

    try:
        metrics = integrate(
            robot, s, parked, commands(), watch and (lambda *args: watch(agent, *args))
        )
        fail = judge(s, metrics)
    except ValueError as err:
        metrics = {}
        fail = str(err)
    return {
        "success": not fail,
        "reason": fail,
        "selected": agent.kind,
        "views": agent.samples,
        "visual_turns": agent.turns,
        "diameter_mm": agent.diameter if agent.kind == "shaft" else None,
        "pitch_mm": agent.pitch if agent.kind == "thread" else None,
        **metrics,
    }
