"""Relative palm target for two anatomical arms sharing a base frame."""
import numpy as np

from .filters import OneEuro
from .human import SIDES, unit
from .kinematics import attr, rotation, vector


def palm_offset(side, tree, base, link):
    """Transform the URDF palm reference into the wrist-centred tool frame."""
    p, r = np.zeros(3), np.eye(3)
    for joint in tree.chain(base, link):
        if joint.get("type") != "fixed":
            raise ValueError("The palm reference must be fixed to the tool")
        origin = joint.find("origin")
        p += r @ vector(attr(origin, "xyz", "0 0 0"))
        r = r @ rotation(attr(origin, "rpy", "0 0 0"))
    arm = side.arm
    tip, rot, _, _ = arm.forward(arm.q)
    wrist = arm.forward(arm.q, side.anatomy.wrist)[0]
    return rot.T @ (tip-wrist) + p


def relocate(side, target, shift, state):
    """Solve the two-link triangle, preserving the nearest elbow plane."""
    wrist, elbow, hinge, orientation, dt = target
    an = side.anatomy
    a, b = an.lengths
    i = an.index
    limit = min(np.pi, max(an.sign*(side.arm.high[i]-an.straight),
                           an.sign*(side.arm.low[i]-an.straight)))
    delta = wrist + shift - an.shoulder
    length = np.linalg.norm(delta)
    if length < 1e-5:
        return target
    axis = unit(delta)
    dist = np.clip(length, max(.001, np.hypot(a+b*np.cos(limit), b*np.sin(limit))), a+b)
    along = (a*a-b*b+dist*dist)/(2*dist)
    pole = elbow-an.shoulder
    pole -= (pole @ axis)*axis
    if np.linalg.norm(pole) < 1e-5:
        return target
    bend = np.arccos(np.clip((dist*dist-a*a-b*b)/(2*a*b), -1., 1.))
    goal = an.shoulder + dist*axis
    joint = an.shoulder + along*axis + np.sqrt(max(0., a*a-along*along))*unit(pole)
    state.update(independent_wrist_m=wrist.tolist(), wrist_goal_m=goal.tolist(),
                 target_flex_deg=float(np.degrees(bend)),
                 clipped=bool(state["clipped"] or abs(dist-length) > 1e-6))
    return goal, joint, (i, an.straight+an.sign*bend), orientation, dt


class Bimanual:
    def __init__(self, cfg, sides, offsets):
        self.left, self.right = (sides[k] for k in SIDES)
        self.offsets = offsets
        self.near, self.far, self.clearance, self.cap = vector(
            [cfg["near_m"], cfg["far_m"], cfg["wrist_clearance_m"], cfg["max_adjust_m"]], 4)
        if not 0 < self.near < self.far or min(self.clearance, self.cap) <= 0:
            raise ValueError("Invalid bimanual distances")
        self.relative = OneEuro((2.2, 5.))
        self.reset()

    def reset(self):
        self.relative.reset()
        self.shift = np.zeros(3)
        self.normal = unit(self.left.anatomy.shoulder-self.right.anatomy.shoulder)
        self.seen = 0

    def apply(self, palms, tracking, stamp, dt):
        arms = (self.left, self.right)
        if any(s.pending is None for s in arms):
            self.reset()
            return
        l, r = (s.pending for s in arms)
        delta = l[0]-r[0]
        desired = np.zeros(3)
        active = all(k in palms and tracking[k]["palm"] and tracking[k]["hand"]
                     and tracking[k].get("fit") != "PREDICTED" for k in SIDES)
        weight = 0.
        if active:
            human = self.left.rotation @ (palms["left"]-palms["right"])
            relative = self.relative.update(human, stamp)
            gap = np.linalg.norm(relative)
            u = np.clip((self.far-gap)/(self.far-self.near), 0., 1.)
            weight = u*u*(3.-2.*u)
            # Subtract both wrist-to-palm vectors before distributing the
            # relative error equally. The absolute wrist midpoint is retained.
            wanted = relative - l[3] @ self.offsets[0] + r[3] @ self.offsets[1]
            diff = .5*weight*(wanted-delta)
            desired = diff*min(1., self.cap/max(np.linalg.norm(diff), 1e-6))
            self.seen = stamp
            for k in SIDES:
                tracking[k]["palm_delta_m"] = relative.tolist()
        elif stamp-self.seen < 100000:
            desired = self.shift
        # Smooth engagement and loss of a hand without resending any
        # previous sample as a fresh arm or finger observation.
        step = desired-self.shift
        self.shift += step*min(1., .85*min(dt, .06)/max(np.linalg.norm(step), 1e-6))
        sep = delta+2*self.shift
        gap = np.linalg.norm(sep)
        # Clearance remains independent of hand association. Never feed the
        # projected displacement back into the release filter.
        if gap > .01 and (gap >= self.clearance or sep @ self.normal > 0):
            self.normal = sep/gap
        correction = self.shift
        if gap < self.clearance:
            correction = .5*(self.clearance*self.normal-delta)
        elif weight == 0 and np.linalg.norm(correction) < 1e-6:
            return
        for k, side, shift in zip(SIDES, arms, (correction, -correction)):
            state = tracking[k]
            state.update(pair_weight=float(weight), wrist_clearance=bool(gap < self.clearance))
            side.pending = relocate(side, side.pending, shift, state)
