"""Per-person segment lengths and RGB-D fusion in shoulder-relative axes."""
from collections import deque

import cv2
import numpy as np

from .kinematics import vector

MAX_FLEX = np.radians(160.)


def chain(points, field):
    try:
        xyz = np.array([vector(p[field]) for p in points])
    except (KeyError, TypeError, ValueError):
        return None
    if field == "camera_m" and np.min(xyz[:, 2]) <= 0:
        return None
    return xyz


def quality(points):
    return min(float(p.get("depth_quality", 1.)) for p in points)


def folded(upper, forearm):
    # Same limit as the two-sphere elbow solver. At a near-complete fold
    # the bend-plane normal becomes undefined even with two good lengths.
    return upper @ forearm < np.cos(MAX_FLEX)*np.linalg.norm(upper)*np.linalg.norm(forearm)


def reach_conflict(bones, sizes, model):
    # Normalize reach for different subject scales. An apparently short
    # reach alone is expected for a real bend. Require a conflicting model
    # AND disagreement about depth along the shoulder-to-wrist vector.
    reach = bones[0]+bones[1]
    length = sizes[0]+sizes[1]
    ratio = np.linalg.norm(reach)/length
    if ratio >= .5 or model is None:
        return False
    m = model[2]-model[0]
    scale = np.linalg.norm(np.diff(model, axis=0), axis=1).sum()
    return (np.linalg.norm(m)/scale - ratio > .28 and
            abs(m[2]/scale-reach[2]/length) > .35)


def projection(points, pose, aspect):
    def uv(p):
        return vector([p["x"]*aspect, p["y"]], 2)
    pixels = np.array([uv(p) for p in points])
    try:
        span = np.linalg.norm(uv(pose[11])-uv(pose[12]))
    except (KeyError, TypeError, ValueError):
        span = .25  # opposite shoulder outside view, in image-height units
    ratio = np.linalg.norm(np.diff(pixels, axis=0), axis=1)/max(.12, span)
    return np.clip((ratio-.06)/.29, 0., 1.)


def palm_axes(p):
    x = 3*(p[1]-p[-1]) + p[2] - p[3]
    y = p[1:].mean(axis=0) - p[0]
    z = np.cross(x, y)
    if np.linalg.norm(y) < .01 or np.linalg.norm(z) < .001:
        return None
    y, z = y / np.linalg.norm(y), z / np.linalg.norm(z)
    return np.column_stack((np.cross(y, z), y, z))


def palm_depth(frame, landmarks):
    """Use only reliable, geometrically consistent palm depths for rotation."""
    points = [landmarks[i] for i in (0, 5, 9, 13, 17)]
    xyz = chain(points, "camera_m")
    if xyz is None or quality(points) < .4 or frame is None:
        return frame, False
    depth = palm_axes(xyz)
    if depth is None or not .035 < np.linalg.norm(xyz[1]-xyz[-1]) < .15:
        return frame, False
    lengths = np.linalg.norm(xyz[1:]-xyz[0], axis=1)
    if lengths.min() < .03 or lengths.max() > .16:
        return frame, False
    shift = cv2.Rodrigues(depth @ frame.T)[0]
    if np.linalg.norm(shift) > .75:
        return frame, False
    return cv2.Rodrigues(.35*quality(points)*shift)[0] @ frame, True


class PalmDirection:
    """Check the sign of foreshortened hands without trusting a noisy palm normal."""
    def __init__(self):
        self.stamp = self.count = 0
        self.direction = None

    @staticmethod
    def measure(points):
        root = points[0]
        knuckles = [points[i] for i in (5, 9, 13, 17)
                    if points[i].get("depth_quality", 0.) >= .4]
        if root.get("depth_quality", 0.) < .35 or len(knuckles) < 3:
            return None
        xyz = chain([root, *knuckles], "camera_m")
        if xyz is None:
            return None
        vectors = xyz[1:]-xyz[0]
        mean = vectors.mean(axis=0)
        length = np.linalg.norm(mean)
        # All knuckles must support the depth order, even when the outer
        # two project together and the transverse axis is ill-conditioned.
        if (not .045 < length < .13 or abs(mean[2]) < .03
                or min(vectors[:, 2]*np.sign(mean[2])) < .015
                or max(np.linalg.norm(vectors-mean, axis=1)) > .055):
            return None
        return mean/length

    @staticmethod
    def transverse(points, forward, camera, minimum):
        # The index-to-little axis lies in the plane of the two image
        # rays and is perpendicular to the palm's forward direction.
        k = camera.get("intrinsics")
        if not isinstance(k, dict):
            return None
        if not all(isinstance(k.get(n), (int, float)) and np.isfinite(k[n])
                   for n in ("fx", "fy", "cx", "cy")) or min(k["fx"], k["fy"]) <= 0:
            return None

        def ray(p):
            return np.array([(p["x"]*camera["image_width"]-k["cx"])/k["fx"],
                             (p["y"]*camera["image_height"]-k["cy"])/k["fy"], 1.])

        try:
            index, little = ray(points[5]), ray(points[17])
        except (KeyError, TypeError, ValueError):
            return None
        span, center = index-little, (index+little)/2
        if (not np.isfinite(span).all() or np.linalg.norm(span) < .035
                or abs(center @ forward) < minimum*np.linalg.norm(center)):
            return None
        axis = span-center*((span @ forward)/(center @ forward))
        return axis/np.linalg.norm(axis)

    def update(self, frame, points, stamp, camera):
        direction = self.measure(points)
        if stamp-self.stamp > 100000:
            self.count = 0
        if direction is not None:
            if self.count and direction @ self.direction > .87:
                direction = .6*self.direction + .4*direction
                direction /= np.linalg.norm(direction)
            else:
                self.count = 0
            self.direction, self.stamp = direction, stamp
            self.count += 1
        if frame is None:
            return frame, None
        y = frame[:, 1]
        reversed_depth = (self.count >= 3 and y[2]*self.direction[2] < 0
                          and y @ self.direction < .5)
        if reversed_depth:
            y = self.direction
        # For an end-on view, image ordering alone can expose an inverted
        # index/little axis even when depth misses the side of the hand.
        x = self.transverse(points, y, camera, .25 if reversed_depth else .65)
        if x is not None and (reversed_depth or x @ frame[:, 0] < .15):
            return np.column_stack((x, y, np.cross(x, y))), "DEPTH_SIGN" if reversed_depth else "IMAGE_ORDER"
        return frame, None


class Limb:
    def __init__(self):
        self.lengths = deque(maxlen=35)
        self.last = 0
        self.anchor = None
        self.anchor_us = 0
        self.pending = None

    @staticmethod
    def change(a, b):
        dots = np.r_[np.sum(a*b, axis=1), a[0] @ a[1], b[0] @ b[1]]
        u, v, bend, prior = np.degrees(np.arccos(np.clip(dots, -1., 1.)))
        return max(u, v, abs(bend-prior))

    @staticmethod
    def directions(body):
        wrist, elbow = body
        bones = np.array([elbow, wrist-elbow])
        return bones / np.maximum(np.linalg.norm(bones, axis=1)[:, None], 1e-6)

    def confirm(self, body, source, stamp, follow=False):
        if self.anchor is None or stamp-self.anchor_us > 600000:
            return True
        current = self.directions(body)
        if self.change(current, self.anchor) < 48:
            self.pending = None
            return True
        # Repeated samples of a single bad depth patch are common. Require
        # a stable source and direction over time, even across an arm reset.
        mode = source == "MODEL"
        if self.pending is not None:
            previous, mono, first, last, count = self.pending
            if mono == mode and stamp-last < 90000 and self.change(current, previous) < 16:
                # During a crossing, compare consecutive model poses. A
                # moving forearm can leave the first candidate in <100 ms.
                # Depth patches still require agreement with that first pose.
                candidate = current if follow and mode else previous
                self.pending = candidate, mono, first, stamp, count+1
                return count >= 3 and stamp-first >= 95000
        self.pending = current, mode, stamp, stamp, 1
        return False

    def consistent(self, direction, model, stamp, basis=None):
        # Compare to the last *accepted* bones, before averaging directions.
        # An inverted upper arm must not win merely by passing depth quality.
        if self.anchor is None or stamp-self.anchor_us > 500000:
            return True
        if basis is not None:
            direction, model = direction @ basis, model @ basis
        stereo = self.change(direction, self.anchor)
        return stereo < 48 or self.change(model, self.anchor) + 25 >= stereo

    def accept(self, body, stamp):
        self.anchor = self.directions(body)
        self.anchor_us = stamp
        self.pending = None

    def depth_fold(self, bones, sizes, model, stamp, basis):
        if folded(*bones):
            return True
        if not reach_conflict(bones, sizes, model):
            return False
        # With a physically possible deep bend, keep stereo if it still
        # agrees with the last accepted pose and only the model jumped.
        if self.anchor is not None and stamp-self.anchor_us < 150000:
            direction = bones/sizes[:, None]
            if basis is not None:
                direction = direction @ basis
            if self.change(direction, self.anchor) < 12:
                return False
        return True

    def measure(self, points, use_depth, fallback, stamp, basis=None):
        # Directions are translation invariant. Never subtract landmarks from
        # different origins or use one optical point in a pose-model chain.
        if stamp - self.last > 1_000_000:
            self.lengths.clear()
        model = chain(points, "model_m")
        optical = chain(points, "camera_m") if use_depth else None
        reason = "INVALID_DEPTH" if use_depth else "INVALID_MODEL"
        if model is not None:
            segments = np.diff(model, axis=0)
            sizes = np.linalg.norm(segments, axis=1)
            if np.any((sizes < .07) | (sizes > .65)) or folded(*segments):
                model = None
                if not use_depth:
                    reason = "LIMB_LENGTH"
        if optical is not None:
            bones = np.diff(optical, axis=0)
            sizes = np.linalg.norm(bones, axis=1)
            q = quality(points)
            typical = np.median(self.lengths, axis=0) if len(self.lengths) >= 5 else None
            if not np.isfinite(q) or q < .18:
                reason = "DEPTH_QUALITY"
            elif np.any((sizes < .07) | (sizes > .65)) or (
                    typical is not None and np.max(abs(sizes/typical-1)) > .42):
                reason = "LIMB_LENGTH"
            elif self.depth_fold(bones, sizes, model, stamp, basis):
                reason = "DEPTH_FOLD"
            else:
                direction = bones / sizes[:, None]
                source = "DEPTH"
                if model is not None:
                    model_dir = np.diff(model, axis=0)
                    model_dir /= np.linalg.norm(model_dir, axis=1)[:, None]
                    if (fallback and np.min(np.sum(direction*model_dir, axis=1)) < .60
                            and not self.consistent(direction, model_dir, stamp, basis)):
                        lengths = typical if typical is not None else np.linalg.norm(np.diff(model, axis=0), axis=1)
                        body = np.cumsum(model_dir*lengths[:, None], axis=0)
                        return body[::-1].copy(), "MODEL", "DIRECTION_CONFLICT"
                    if q < .75 and np.min(np.sum(direction*model_dir, axis=1)) > .35:
                        weight = min(.65, (.75-q)*1.2)
                        direction = (1-weight)*direction + weight*model_dir
                        direction /= np.linalg.norm(direction, axis=1)[:, None]
                        source = "FUSED"
                if q >= .45 and all("depth_quality" in p for p in points):
                    self.lengths.append(sizes)
                    self.last = stamp
                lengths = sizes if typical is None else .8*typical + .2*sizes
                relative = np.cumsum(direction*lengths[:, None], axis=0)
                return relative[::-1].copy(), source, None
        if model is None or (use_depth and not fallback):
            return None, "HOLD", reason
        bones = np.diff(model, axis=0)
        if len(self.lengths) >= 5:
            bones *= (np.median(self.lengths, axis=0)/np.linalg.norm(bones, axis=1))[:, None]
        return np.cumsum(bones, axis=0)[::-1].copy(), "MODEL", reason if use_depth else None
