"""Relative palm target for two anatomical arms sharing a base frame."""
import numpy as np

from .filters import OneEuro, StillnessGate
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
        self.still = StillnessGate(cfg.get("still_relative_m", 0.))
        self.crossing = Crossing(self.left, self.right, self.cap)
        self.reset()

    def reset(self):
        self.crossing.reset()
        self.release()

    def release(self):
        self.relative.reset()
        self.still.reset()
        self.shift = np.zeros(3)
        self.normal = unit(self.left.anatomy.shoulder-self.right.anatomy.shoulder)
        self.seen = 0

    def apply(self, palms, tracking, stamp, dt):
        arms = (self.left, self.right)
        if any(s.pending is None for s in arms):
            self.release()
            return
        l, r = (s.pending for s in arms)
        delta = l[0]-r[0]
        desired = np.zeros(3)
        active = all(k in palms and tracking[k]["palm"] and tracking[k]["hand"]
                     and tracking[k].get("fit") != "PREDICTED" for k in SIDES)
        weight = 0.
        if not active or self.crossing.active:
            self.still.reset()
        if active:
            human = self.left.rotation @ (palms["left"]-palms["right"])
            relative = self.relative.update(human, stamp)
            if not self.crossing.active:
                relative = self.still.update(human, relative, stamp)
            gap = np.linalg.norm(relative)
            u = np.clip((self.far-gap)/(self.far-self.near), 0., 1.)
            weight = u*u*(3.-2.*u)
            # Subtract both wrist-to-palm vectors before distributing the
            # relative error equally. The absolute wrist midpoint is retained.
            wanted = relative - l[3] @ self.offsets[0] + r[3] @ self.offsets[1]
            diff = .5*weight*(wanted-delta)
            desired = diff*min(1., self.cap/max(np.linalg.norm(diff), 1e-6))
            # Even a stable relative measurement can be perturbed by a
            # change in the opposite wrist estimate or palm offsets.
            if (weight > 0 and self.still.anchor is not None
                    and np.linalg.norm(desired-self.shift) < self.still.radius):
                desired = self.shift
            self.seen = stamp
            for k in SIDES:
                tracking[k]["palm_delta_m"] = relative.tolist()
                tracking[k]["pair_still"] = self.still.anchor is not None
        elif stamp-self.seen < 100000:
            desired = self.shift
        # Smooth engagement and loss of a hand without resending any
        # previous sample as a fresh arm or finger observation.
        step = desired-self.shift
        self.shift += step*min(1., .85*min(dt, .06)/max(np.linalg.norm(step), 1e-6))
        if self.crossing.active:
            # The wrist-to-palm offsets can reverse a real crossing, especially
            # with closed fists. Preserve the signed wrist order and give the
            # two forearms separate approach paths instead of swapping labels.
            correction = self.crossing.correction(delta)
            self.shift = correction.copy()
            # Bias the elbow pole as well. Moving just the endpoints can
            # route both forearms through the same space during the approach.
            pole = self.crossing.layer*(.045*self.crossing.depth + .110*self.crossing.up)
            for k, side, shift, bias in zip(SIDES, arms, (correction, -correction), (pole, -pole)):
                state = tracking[k]
                state.update(crossing=True, pair_weight=0., wrist_clearance=True)
                wrist, elbow, *rest = side.pending
                side.pending = relocate(side, (wrist, elbow+bias, *rest), shift, state)
            return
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


class Crossing:
    """Latch anatomical order from multiple frames, independent of hand labels."""
    def __init__(self, left, right, cap):
        self.cap = cap
        self.sides = left, right
        self.lateral = unit(left.anatomy.shoulder-right.anatomy.shoulder)
        self.depth = left.rotation[:, 2]
        self.up = -left.rotation[:, 1]
        self.reset()

    def reset(self):
        self.votes = self.release_votes = 0
        self.active = False
        self.seen = self.confirmed = 0
        self.layer = 1.
        self.depth_votes = []

    def observe(self, msg):
        stamp = msg["sample_mono_us"]
        if stamp-self.seen > 150000:
            self.reset()
        pose = msg.get("pose")
        if not msg.get("valid") or not isinstance(pose, list) or len(pose) != 33:
            return
        points = [pose[k] for k in (11, 12, 15, 16)]
        for p in points:
            if not isinstance(p, dict):
                return
            values = [p.get(k) for k in ("visibility", "presence", "x")]
            if not all(isinstance(v, (int, float, np.number)) and np.isfinite(v) for v in values):
                return
            if min(values[:2]) < .55:
                return
        a, b, l, r = points
        width = a["x"]-b["x"]
        if abs(width) < .07:
            self.reset()
            return
        ratio = (l["x"]-r["x"])/width
        # Wrists can briefly exchange labels where the two silhouettes
        # overlap. Keep a bounded ambiguity band around the midline.
        if self.active and -.06 <= ratio < .18 and stamp-self.confirmed < 300000:
            self.release_votes = 0
            self.seen = stamp
        elif ratio > .06:
            self.release_votes += 1
            if not self.active or self.release_votes >= 3 or ratio > .6:
                self.reset()
        elif ratio < -.06:
            self.release_votes = 0
            if not self.active:
                self.votes += 1
                z = [p.get("camera_m") for p in (l, r)]
                if all(isinstance(v, (list, tuple, np.ndarray)) and len(v) == 3 and
                       isinstance(v[2], (int, float, np.number)) and np.isfinite(v[2]) for v in z):
                    diff = z[0][2]-z[1][2]
                    if .035 < abs(diff) < .4:
                        self.depth_votes.append(np.sign(diff))
                self.active = self.votes >= 2
                if self.active:
                    # Preserve the existing approach lane when the operator's
                    # depths disagree. Reversing the depth order while the
                    # wrists overlap would require passing through the other arm.
                    left, right = [s.arm.forward(s.arm.q, s.anatomy.wrist)[0] for s in self.sides]
                    separation = self.depth @ (left-right)
                    if abs(separation) > .08:
                        self.layer = np.sign(separation)
                    elif abs(sum(self.depth_votes)) >= 2:
                        self.layer = np.sign(sum(self.depth_votes))
            self.seen = self.confirmed = stamp

    def correction(self, delta):
        side = delta @ self.lateral
        order = min(side, -.160)
        separation = max(self.layer*(delta @ self.depth), .170)
        lift = max(self.layer*(delta @ self.up), .205)
        change = ((order-side)*self.lateral +
                  (self.layer*separation-delta @ self.depth)*self.depth +
                  (self.layer*lift-delta @ self.up)*self.up)
        return .5*change*min(1., 2*self.cap/max(1e-8, np.linalg.norm(change)))
