"""URDF tree selection, affine mimic reduction and differential kinematics."""
from xml.etree import ElementTree as ET

import cv2
import numpy as np


def vector(values, size=3):
    if isinstance(values, str):
        values = values.split()
    v = np.asarray(values, dtype=float)
    if v.shape != (size,) or not np.isfinite(v).all():
        raise ValueError(f"Expected {size} finite numbers, got {values}")
    return v


def rotation(rpy):
    x, y, z = vector(rpy)
    return (cv2.Rodrigues(np.array([0., 0., z]))[0] @
            cv2.Rodrigues(np.array([0., y, 0.]))[0] @
            cv2.Rodrigues(np.array([x, 0., 0.]))[0])


def attr(element, name, default):
    return element.get(name, default) if element is not None else default


class Tree:
    def __init__(self, path):
        root = ET.parse(path).getroot()
        self.links = {link.attrib["name"] for link in root.findall("link")}
        self.parents, self.children = {}, {}
        names = set()
        for j in root.findall("joint"):
            name = j.attrib["name"]
            a, b = (j.find(k).attrib["link"] for k in ("parent", "child"))
            if name in names or b in self.parents or not {a, b} <= self.links:
                raise ValueError(f"Invalid or duplicated joint/link at {name}")
            names.add(name)
            self.parents[b] = (a, j)
            self.children.setdefault(a, []).append((b, j))

    def chain(self, base, tip):
        joints = []
        while tip != base:
            if tip not in self.parents or len(joints) >= len(self.links):
                raise ValueError(f"No chain from {base} to {tip}")
            tip, j = self.parents[tip]
            joints.append(j)
        return joints[::-1]

    def subtree(self, base):
        stack, joints = [base], []
        while stack:
            for child, j in self.children.get(stack.pop(), []):
                if len(joints) >= len(self.links):
                    raise ValueError(f"Cyclic tree at {base}")
                stack.append(child)
                joints.append(j)
        return joints


class Drives:
    """Each moving joint has an affine relation q_j = gain*q_driver + bias."""
    def __init__(self, joints):
        moving = {j.get("name"): j for j in joints if j.get("type") != "fixed"}
        self.names = [n for n, j in moving.items() if j.find("mimic") is None]
        if not self.names:
            raise ValueError("No independent joints in selected chain or subtree")
        n = len(self.names)
        self.low, self.high, self.speed = np.full(n, -np.inf), np.full(n, np.inf), np.full(n, np.inf)
        self.relations = {}
        for name, j in moving.items():
            if j.get("type") not in ("revolute", "continuous", "prismatic"):
                raise ValueError(f"Unsupported joint {name} ({j.get('type')})")
            src, gain, bias, seen = name, 1., 0., set()
            while src not in self.names:
                if src not in moving or src in seen:
                    raise ValueError(f"Missing or cyclic mimic source at {name}")
                seen.add(src)
                mimic = moving[src].find("mimic")
                bias += gain * float(mimic.get("offset", 0))
                gain *= float(mimic.get("multiplier", 1))
                src = mimic.attrib["joint"]
            i = self.names.index(src)
            self.relations[name] = i, gain, bias
            limit = j.find("limit")
            velocity = float(attr(limit, "velocity", 0))
            if not np.isfinite([gain, bias, velocity]).all() or velocity <= 0:
                raise ValueError(f"Invalid mimic or missing positive velocity at {name}")
            if gain:
                self.speed[i] = min(self.speed[i], velocity / abs(gain))
            if j.get("type") != "continuous":
                lo, hi = vector([limit.get("lower"), limit.get("upper")], 2)
                if lo > hi or (not gain and not lo <= bias <= hi):
                    raise ValueError(f"Invalid range at {name}")
                if gain:
                    a, b = sorted(((lo - bias) / gain, (hi - bias) / gain))
                    self.low[i] = max(self.low[i], a)
                    self.high[i] = min(self.high[i], b)
        if np.any(self.low > self.high):
            raise ValueError(f"Inconsistent mimic limits for {self.names}")

    def values(self, q, prefix, positions, mimic):
        for name, (i, gain, bias) in self.relations.items():
            dest = positions if name in self.names else mimic
            dest[prefix + name] = float(q[i] * gain + bias)


class Arm(Drives):
    def __init__(self, tree, cfg):
        joints = tree.chain(cfg["base"], cfg["tip"])
        super().__init__(joints)
        self.elbow = cfg.get("elbow")
        self.parts = []
        for j in joints:
            origin = j.find("origin")
            pos = vector(attr(origin, "xyz", "0 0 0"))
            rot = rotation(attr(origin, "rpy", "0 0 0"))
            axis = vector(attr(j.find("axis"), "xyz", "1 0 0"))
            if np.linalg.norm(axis) < 1e-8:
                raise ValueError(f"Invalid axis at {j.get('name')}")
            axis /= np.linalg.norm(axis)
            self.parts.append((pos, rot, axis, j.get("type"), self.relations.get(j.get("name")),
                               j.find("child").get("link")))
        if self.elbow and self.elbow not in [part[-1] for part in self.parts]:
            raise ValueError(f"Elbow {self.elbow} outside selected chain")
        self.tool = vector(cfg.get("tool_xyz", [0]*3))
        self.tool_rot = rotation(cfg.get("tool_rpy", [0]*3))
        self.q = vector(cfg["home"], len(self.names))
        if np.any((self.q < self.low) | (self.q > self.high)):
            raise ValueError("Home outside URDF limits")

        self.continuity = float(cfg.get("continuity", .018))
        if not 0 <= self.continuity <= 1:
            raise ValueError("Invalid continuity weight")
        self.reset_motion()

    def reset_motion(self):
        self.velocity = np.zeros_like(self.q)

    def forward(self, q, point_link=None):
        # Rows 0:3 wrist translation, 3:6 world angular velocity, 6:9 elbow.
        p, r = np.zeros(3), np.eye(3)
        axes, origins, indices = [], [], []
        elbow, cut = None, 0
        point, end = None, 0
        for xyz, rot, axis, kind, relation, link in self.parts:
            p, r = p + r @ xyz, r @ rot
            if relation:
                i, gain, bias = relation
                value = gain * q[i] + bias
                slide = kind == "prismatic"
                indices.append(i)
                axes.append((r @ axis) * gain)
                origins.append(None if slide else p)
                if slide:
                    p = p + r @ (axis * value)
                else:
                    r = r @ cv2.Rodrigues(axis * value)[0]
            if link == self.elbow:
                elbow, cut = p, len(axes)
            if link == point_link:
                point, end = p, len(axes)
        if point_link is None:
            point, end = p + r @ self.tool, len(axes)
        if point is None:
            raise ValueError(f"Unknown point link {point_link}")
        p, r = point, r @ self.tool_rot
        jac = np.zeros((9, len(q)))
        for k, (i, axis, origin) in enumerate(zip(indices, axes, origins)):
            if origin is None:
                if k < end:
                    jac[:3, i] += axis
                if k < cut:
                    jac[6:, i] += axis
            else:
                if k < end:
                    jac[:3, i] += np.cross(axis, p-origin)
                jac[3:6, i] += axis
                if k < cut:
                    jac[6:, i] += np.cross(axis, elbow-origin)
        return p, r, elbow, jac

    def solve(self, goal, orientation, elbow, dt, weights, point_link=None, hinge=None):
        # Damped least squares with active bounds. Re-solve the free columns
        # after saturating a joint, including in underactuated chains.
        p, r, e, jac = self.forward(self.q, point_link)
        error = np.zeros(9)
        error[:3] = goal - p
        if orientation is not None:
            error[3:6] = cv2.Rodrigues(orientation @ r.T)[0].ravel()
        else:
            jac[3:6] = 0
        if elbow is not None:
            error[6:] = elbow - e
        a, b = weights[:, None] * jac, weights * error
        # Penalise changes in joint velocity, with a decaying prior so a
        # redundant joint does not continue to coast at a stationary target.
        if self.continuity:
            a = np.vstack((a, self.continuity*np.eye(len(self.q))))
            b = np.r_[b, self.continuity*.5*dt*self.velocity]
        step = self.speed * dt
        low = np.maximum(self.low - self.q, -step)
        high = np.minimum(self.high - self.q, step)
        dq = np.zeros_like(self.q)
        free = np.arange(len(dq))
        if hinge is not None:
            i, target = hinge
            dq[i] = np.clip(target - self.q[i], low[i], high[i])
            free = free[free != i]
        bounded_step(a, b, low, high, dq, free)
        self.velocity = dq / dt
        self.q = np.clip(self.q + dq, self.low, self.high)
        return float(np.linalg.norm(goal - self.forward(self.q, point_link)[0]))


def bounded_step(a, b, low, high, dq, free):
    """Active-set damped least squares with any preassigned axes in dq."""
    while free.size:
        f = a[:, free]
        x = np.linalg.solve(f.T @ f + 0.025**2 * np.eye(len(free)), f.T @ (b - a @ dq))
        bounded = np.clip(x, low[free], high[free])
        if np.array_equal(bounded, x):
            dq[free] = x
            break
        k = np.argmax(abs(x - bounded))
        dq[free[k]] = bounded[k]
        free = np.delete(free, k)
