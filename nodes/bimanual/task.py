from dataclasses import dataclass

import cv2
import mujoco as mj
import numpy as np

from .policy import VideoPolicy, observe
from .rig import CLOSE, HANDLE, ROT, SIDES, SPAN, matrix


@dataclass
class Case:
    task: str
    diameter: float
    pitch: float
    angle: float
    tilt: float
    xyz: list
    offsets: list

    def __post_init__(self):
        u, v = np.tan(np.deg2rad([self.angle, self.tilt]))
        self.frame = matrix(np.array([u, 1.0, v]) / np.linalg.norm([u, 1.0, v]))
        self.center = np.array(self.xyz) * 0.001
        self.goal = np.array([[0.0, SPAN, 0.0], [0.0, -SPAN, 0.0]])
        self.start = self.goal + np.array(self.offsets) * 0.001


def rot(theta):
    return cv2.Rodrigues(np.array([0.0, theta, 0.0]))[0]


def configure(robot, s):
    m = robot.m
    # Anchor positions and orientation of the anti-rotation slides.
    for side in SIDES:
        b = m.body(side + "_tool")
        b.pos[:] = s.center
        mj.mju_mat2Quat(b.quat, s.frame.ravel())
    r = s.diameter * 0.0005
    m.geom("peg").size[0] = r
    for j in range(24):
        g = m.geom(f"wall{j}")
        mat = rot(2 * np.pi * j / 24)
        g.pos[:] = mat @ np.array([r + 0.0056, 0.024 - SPAN, 0])
        mj.mju_mat2Quat(g.quat, mat.ravel())
        g.size[2] = (r + 0.006) * np.tan(np.pi / 24)
    robot.reset()
    robot.d.qpos[38:44] = s.start.ravel()


def targets(s, handles, roll):
    return [
        (s.center + s.frame @ h, s.frame @ rot(roll if i else 0.0) @ ROT[i])
        for i, h in enumerate(handles)
    ]


START = -0.48
SWING = 0.6
STEPS = 10
DT = 0.002


def plan(s, policy):
    """Adapt human phase trajectories to a sensed tool pair and work order."""
    video = isinstance(policy, VideoPolicy)
    action = policy.action if video else s.task
    if action == "abstain":
        raise ValueError("示范不足，未执行")
    nut = action == "thread"
    rest = START if video or nut else 0.0
    curves = policy.curves if video else policy
    swing = policy.swing if video else SWING
    if video:
        # Axial spacing follows the tool geometry. Transverse motion comes
        # exclusively from the fitted field, including the last waypoint.
        goal = s.start.copy()
        goal[:, 1] = [SPAN, -SPAN]
        goal[:, [0, 2]] = policy.lateral(s.start, 1.0)
    else:
        goal = s.goal
    meet = goal.copy()
    meet[1, 1] -= 0.005
    knots = []
    phases = []

    def add(name, h, roll, grip):
        knots.append((h.copy(), roll, grip))
        phases.append(name)

    def curve(name, j, n):
        return curves[name][round(1000 * j / n)]

    outward = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
    for j in range(36):
        p = np.array([curve(k, j, 35) for k in SIDES])
        add(
            "reach",
            s.start + outward * (0.00024 + 0.019 * (1 - p[:, None])),
            rest,
            [0.0, 0.0],
        )
    for j in range(1, 76):
        p = np.array([curve(k, j, 75) for k in SIDES])
        add(
            "grip",
            s.start + outward * (0.00024 * np.minimum(1.0, (1 - p[:, None]) * 10)),
            rest,
            p,
        )

    def move(phase, name, a, b, n):
        for j in range(1, n + 1):
            p = curve(name, j, n)
            h = a + (b - a) * p
            if video and phase == "align":
                h[:, [0, 2]] = policy.lateral(a, p)
            add(phase, h, rest, [1.0, 1.0])

    move("align", action, s.start, meet, 55)
    move("engage", "seat", meet, goal, 28)
    if not nut:
        final = goal.copy()
        final[1, 1] += s.diameter * 0.001
        move("insert", "seat", goal, final, 40)
    else:
        # Passive one-way T wrench, no powered spindle.
        final = goal.copy()
        count = 23
        for k in range(count):
            for j in range(1, 28):
                p = curve("drive", j, 27)

                add("drive", final, START + p * swing, [1.0, 1.0])
            if k + 1 < count:
                for j in range(1, 28):
                    add(
                        "return",
                        final,
                        START + (1 - curve("return", j, 27)) * swing,
                        [1.0, 1.0],
                    )
    knots.extend([knots[-1]] * 10)
    phases.extend(["hold"] * 10)
    return knots, phases


def execute(robot, s, policy, watch=None):
    m, d = robot.m, robot.d
    configure(robot, s)
    video = isinstance(policy, VideoPolicy)
    d.qpos[44] = START if video or s.task == "thread" else 0.0
    work = observe(robot, s.diameter, s.pitch) if video else s
    driving = policy.action == "thread" if video else s.task == "thread"
    path, phases = plan(work, policy)
    # Use increments of the two carriage encoders relative to their first
    # sample. No knowledge of the simulated origins is needed for feedback.
    origin = d.qpos[38:44].reshape(2, 3).copy() - work.start
    engaged = path[phases.index("drive")][0].copy() if driving else None
    ik = mj.MjData(m)
    ik.qpos[:38] = robot.home
    offset = np.zeros((2, 3))

    def command(j):
        h, roll, grip = path[j]
        q = robot.solve(targets(work, h + offset, roll), ik)
        for i in range(2):
            q[7 + 19 * i : 19 + 19 * i] = CLOSE * grip[i]
        return q

    prev = command(0)
    telemetry = [0.0]

    def legacy_commands():
        stop = None
        turn = 0.0
        for j in range(1, len(path)):
            phase = phases[j]
            if phase in ("drive", "return", "hold") and driving:
                if turn >= 2.035 and stop is None:
                    stop = (j, path[j - 1][1])
                if stop is not None:
                    phase = "hold"
                    path[j] = (engaged.copy(), stop[1], path[j][2])
                # Feed follows the measured tool, not a motorized angle reference.
                path[j][0][1, 1] = engaged[1, 1] + turn * work.pitch * 0.001
            if phase in ("engage", "insert", "drive", "return", "hold"):
                error = path[j - 1][0] - np.round(
                    d.qpos[38:44].reshape(2, 3) - origin, 5
                )
                offset[:] += np.clip(error * 0.48, -0.00012, 0.00012)
            q = command(j)
            yield j, len(path), phase, q
            turn = telemetry[0]
            if stop and j - stop[0] >= 10:
                break

    return integrate(robot, s, prev, legacy_commands(), watch, telemetry)


def integrate(robot, s, prev, commands, watch=None, telemetry=None):
    """Apply joint commands, advance contacts and score. Only the legacy
    encoder-driven baseline subscribes to the simulated output angle."""
    m, d = robot.m, robot.d
    d.qpos[:38] = prev
    gripids = np.array([m.geom(k + "_grip").id for k in SIDES])
    # A palm has at most four grip pads, require finger contacts as well.
    pad = np.array(
        [
            "_pad" in m.geom(i).name and not "_base_link" in m.geom(i).name
            for i in range(m.ngeom)
        ]
    )
    palm = np.array(["_base_link_pad" in m.geom(i).name for i in range(m.ngeom)])
    peak = slip = lead = 0.0
    turn = 0.0
    depth = -1.0
    reference = None
    kept = both = 0
    hits = 0
    maxspeed = np.zeros(7)
    fingers = 0.0
    mj.mj_forward(m, d)
    for j, total, phase, q in commands:
        vel = (q - prev) / (STEPS * DT)
        fingers = max(fingers, abs(vel.reshape(2, 19)[:, 7:]).max())
        maxspeed = np.maximum(maxspeed, np.max(abs(vel[robot.arm]), axis=0))
        for k in range(STEPS):
            # Prescribed position servos for arms and fingers only. The six
            # passive slides and ratchet handle integrate through contacts.
            d.qpos[:38] = prev + vel * (DT * k)
            d.qvel[:38] = vel
            # Freewheel between handle and fastener. Damping on relative
            # reverse velocity transmits torque only on the power stroke.
            d.qfrc_applied[:] = 0
            omega = d.qvel[44] + d.qvel[45]
            torque = -0.00025 * omega
            if depth >= 0 and s.task == "thread" and reference is not None:
                lead_m = s.pitch * 0.001 / (2 * np.pi)
                force = 3500 * (depth - turn * s.pitch) * 0.001 + 2 * (
                    d.qvel[42] - d.qvel[39] - lead_m * omega
                )
                d.qfrc_applied[39] = force
                d.qfrc_applied[42] = -force
                torque += force * lead_m
            d.qfrc_applied[44:46] = torque
            d.qfrc_applied[45] -= 0.0036 * min(0, d.qvel[45])

            mj.mj_step(m, d)
            delta = d.qpos[41:44] - d.qpos[38:41]
            depth = (delta[1] + 2 * SPAN) * 1000
            radius = np.hypot(delta[0], delta[2]) * 1000
            angle = d.qpos[44] + d.qpos[45]
            if reference is None and phase == "drive":
                reference = angle
            if reference is not None:
                turn = (angle - reference) / (2 * np.pi)
            if depth > 0.1:
                peak = max(peak, radius)
            if phase in ("drive", "return", "hold") and s.task == "thread":
                lead = max(lead, abs(turn * s.pitch - depth))
            ids = d.contact.geom
            if np.any(np.max(ids, axis=1) < gripids[0]):
                hits += 1
            if k % 5 == 0 and phase in (
                "align",
                "engage",
                "insert",
                "drive",
                "return",
                "hold",
            ):
                kept += 1
                touch = ids[:, 0]
                grip = ids[:, 1]
                both += int(
                    all(
                        np.count_nonzero((grip == g) & pad[touch]) >= 2
                        and np.any((grip == g) & palm[touch])
                        for g in gripids
                    )
                )
                for i, b in enumerate(robot.palms):
                    p = d.xpos[b] + d.xmat[b].reshape(3, 3) @ HANDLE
                    slip = max(
                        slip,
                        np.linalg.norm(p - d.xpos[m.geom_bodyid[gripids[i]]]) * 1000,
                    )
        if not np.isfinite(d.qpos).all():
            raise ValueError("unstable simulation")
        prev = q
        if watch:
            watch(robot, s, j, total, phase, turn, depth, radius)
        if telemetry is not None:
            telemetry[0] = turn
    if kept == 0:
        raise ValueError("no manipulation")
    return {
        "depth": depth,
        "peak": peak,
        "lead": lead,
        "slip": slip,
        "turns": turn,
        "both": both / kept,
        "hits": hits,
        "fingers": fingers,
        "speed": maxspeed.tolist(),
    }
