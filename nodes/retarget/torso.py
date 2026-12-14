"""Absolute torso axes expressed in the camera's right/down/away convention."""
from collections import deque

import cv2
import numpy as np

from .fusion import chain, quality
from .human import unit


def turn(v):
    return cv2.Rodrigues(np.asarray(v, dtype=float))[0]


def difference(a, b):
    return cv2.Rodrigues(a @ b.T)[0].ravel()


def yaw(axis):
    return np.arctan2(-axis[2], axis[0])


def angles(basis):
    # R_y(yaw) R_z(roll) R_x(pitch) in the optical axis convention.
    return (yaw(basis[:, 0]), np.arctan2(-basis[1, 2], basis[1, 1]),
            np.arcsin(np.clip(basis[1, 0], -1., 1.)))


def points(pose, index, field, confidence):
    pair = pose[index:index+2]
    try:
        if len(pair) != 2 or not all(confidence <= p[k] <= 1 for p in pair
                                     for k in ("visibility", "presence")):
            return None
        if field == "camera_m" and not .4 <= quality(pair) <= 1:
            return None
        return chain(pair, field)
    except (KeyError, ValueError, TypeError):
        return None


class Torso:
    def __init__(self, cfg, confidence):
        self.mode = cfg.get("mode", "camera")
        self.confidence = confidence
        self.depth = cfg.get("use_depth", True)
        self.adaptive = cfg.get("adaptive_filter", True)
        self.axes = [cfg.get("compensate_"+k, True) for k in ("yaw", "pitch", "roll")]
        self.fallback = cfg.get("fallback", "shoulder_yaw")
        self.speed = np.radians(float(cfg.get("max_speed_deg_s", 160)))
        self.predict_us = int(cfg.get("predict_ms", 120))*1000
        if (not all(isinstance(v, bool) for v in [self.depth, self.adaptive, *self.axes]) or
                self.mode not in ("camera", "torso_yaw", "torso") or
                self.fallback not in ("shoulder_yaw", "hold") or
                not 0 < self.speed <= 2*np.pi or not 0 <= self.predict_us <= 180000):
            raise ValueError("Invalid reference_frame settings")
        self.reset()

    def reset(self):
        self.basis = np.eye(3)
        self.widths = deque(maxlen=50)
        self.last = self.seen = self.votes = 0
        self.velocity = np.zeros(3)
        self.pending = None
        self.girdle = {}

    def heading(self, pose, depth, allow_model):
        stereo = points(pose, 11, "camera_m", self.confidence) if depth else None
        model = points(pose, 11, "model_m", self.confidence) if allow_model else None
        if model is not None:
            v = model[0]-model[1]
            if not (.16 < np.linalg.norm(v) < .62 and v[0] > .035):
                model = None
        if stereo is not None:
            axis = stereo[0]-stereo[1]
            width = np.linalg.norm(axis)
            plausible = .19 < width < .62 and axis[0] > .035
            if len(self.widths) >= 6:
                plausible &= abs(width/np.median(self.widths)-1) < .24
            if model is not None:
                # A sleeve or the background can yield confident stereo
                # samples with a wildly different depth at one shoulder.
                plausible &= abs(yaw(axis)-yaw(model[0]-model[1])) < np.radians(28)
            if plausible:
                return stereo, "camera_m"
        return model, "model_m"

    def full(self, shoulders, hips, field, stamp):
        if hips is None:
            return None
        hip = hips[0]-hips[1]
        across = shoulders[0]-shoulders[1]
        down = hips.mean(axis=0)-shoulders.mean(axis=0)
        if not (.10 < np.linalg.norm(hip) < .55 and .18 < np.linalg.norm(down) < .82
                and down[1] > .10 and hip @ across > 0):
            return None
        # Compare both shoulders relative to the hip midpoint. If just one
        # shoulder reaches while the pelvis and opposite shoulder stay put,
        # preserve that motion instead of assigning it to the whole trunk.
        relative = shoulders-hips.mean(axis=0)
        anchor = relative, hip, stamp
        if field in self.girdle:
            old, pelvis, when = self.girdle[field]
            move = np.linalg.norm(relative-old, axis=1)
            if stamp-when < 200000 and np.linalg.norm(hip-pelvis) < .035 and min(move) < .018:
                # Keep a baseline across multiple small steps. A single noisy
                # frame from another source must not replace that baseline.
                if max(move) < .018 or max(move) > 3*min(move):
                    anchor = old, pelvis, stamp
                if max(move) > .009 and max(move) > 3*min(move):
                    down, across = -old.mean(axis=0), old[0]-old[1]
        # The spine fixes vertical. Projecting the shoulder line onto its
        # normal plane avoids mapping an isolated shrug into a body roll.
        vertical = unit(down)
        normal = np.cross(across, vertical)
        if np.linalg.norm(normal) < .12:
            return None
        self.girdle[field] = anchor
        normal = unit(normal)
        return np.column_stack((np.cross(vertical, normal), vertical, normal))

    def update(self, msg, field, fallback):
        if self.mode == "camera" or not any(self.axes) or (self.mode == "torso_yaw" and not self.axes[0]):
            return self.basis, {"mode": self.mode, "status": "CAMERA"}
        stamp = msg["sample_mono_us"]
        pose = msg["pose"] if msg["valid"] and len(msg["pose"]) == 33 else []
        dt = min(.08, (stamp-self.last)*1e-6) if self.last else 0.
        self.last = stamp
        depth = self.depth and field == "camera_m"
        shoulders, source = self.heading(pose, depth, not depth or fallback)
        target = None
        status = "HOLD"
        if shoulders is not None:
            if self.mode == "torso":
                hips = points(pose, 23, source, self.confidence)
                target = self.full(shoulders, hips, source, stamp)
            if target is not None:
                status = "FULL"
            elif self.mode == "torso_yaw" or self.fallback == "shoulder_yaw":
                # Rotate around the camera vertical only. Preserve previous
                # pitch and roll exactly when the hips leave the image.
                change = yaw(shoulders[0]-shoulders[1])-yaw(self.basis[:, 0])
                target = turn([0, change, 0]) @ self.basis
                status = "YAW"
        if target is not None and not all(self.axes):
            y, p, r = (angle if enable else 0. for angle, enable in zip(angles(target), self.axes))
            target = turn([0., y, 0.]) @ turn([0., 0., r]) @ turn([p, 0., 0.])
        if target is not None and self.seen:
            error = difference(target, self.basis)
            angle = np.linalg.norm(error)
            if angle > np.radians(10)+self.speed*dt:
                if self.pending is None or np.linalg.norm(difference(target, self.pending)) > .18:
                    self.votes = 0
                self.pending = target
                self.votes += 1
                if self.votes < 3:
                    target = None
            else:
                self.pending, self.votes = None, 0
        else:
            self.pending, self.votes = None, 0
        if target is None:
            age = stamp-self.seen
            if self.seen and age <= self.predict_us:
                status = "PREDICT"
                self.basis = turn(self.velocity*dt*(1-age/self.predict_us)) @ self.basis
            else:
                status = "HOLD"
                self.velocity.fill(0.)
        else:
            if self.seen:
                # SO(3) exponential smoothing. Small static noise is damped,
                # while coherent turns need very little relative phase lag.
                gain = 1.
                if self.adaptive:
                    cutoff = 2.5+26*min(1., angle/.045)
                    gain = 1-np.exp(-2*np.pi*cutoff*dt)
                step = error*min(gain, self.speed*dt/max(angle, 1e-8))
                if angle < .003:
                    step.fill(0.)
                self.basis = turn(step) @ self.basis
                self.velocity = .55*self.velocity+.45*step/max(dt, 1e-6)
                if angle > .20:
                    status = "ALIGNING"
            else:
                self.basis = target
            self.seen = stamp
            if source == "camera_m" and status != "ALIGNING":
                self.widths.append(np.linalg.norm(shoulders[0]-shoulders[1]))
        y, p, r = np.degrees(angles(self.basis)).tolist()
        info = dict(mode=self.mode, status=status, source=source if target is not None else None,
                    yaw_deg=y, pitch_deg=p, roll_deg=r,
                    basis=self.basis.tolist(), age_ms=(stamp-self.seen)//1000 if self.seen else None)
        return self.basis, info
