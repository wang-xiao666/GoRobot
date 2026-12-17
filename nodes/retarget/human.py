"""MediaPipe semantics only. No robot joint names or actuator conventions."""
from typing import NamedTuple

import numpy as np

from .fusion import Limb, PalmDirection, folded, palm_axes, palm_depth

from .kinematics import vector

SIDES = ("left", "right")
FINGERS = ("thumb", "index", "middle", "ring", "little")
SEGMENTS = {f: ("cmc", "mcp", "ip") if f == "thumb" else ("mcp", "pip", "dip") for f in FINGERS}
FEATURES = {*FINGERS, "opposition", "grasp", "pinch"}
FEATURES.update(f"{f}_{part}" for f in FINGERS for part in SEGMENTS[f])


def unit(v):
    n = np.linalg.norm(v)
    if n < 1e-5:
        raise ValueError("Degenerate landmark geometry")
    return v / n


def extension_evidence(points, pixels):
    # Monocular depth compresses the arm when looking along it. In that case
    # the 2-D elbow is ill-conditioned. For a side view, use projected alignment.
    upper, forearm = np.diff(points, axis=0)
    toward = min(-unit(upper)[2], -unit(forearm)[2])
    forward = np.clip((toward - .60) / .20, 0, 1)
    a, b = np.diff(pixels, axis=0)
    lateral = 0.
    if min(np.linalg.norm(a), np.linalg.norm(b)) > .09:
        lateral = np.clip((unit(a) @ unit(b) - .94) / .05, 0, 1)
    return float(max(forward, lateral))


def palm(landmarks, reference=None):
    # Hand model coordinates share a local origin only within this hand.
    p = np.array([vector(pt["model_m"]) for pt in landmarks])
    if p.shape != (21, 3) or np.max(abs(p)) > 1:
        raise ValueError("Bad hand")
    width = np.linalg.norm(p[5] - p[17])
    if not .02 < width < .18:
        raise ValueError("Invalid palm width")
    # Pool four knuckles to reduce jitter from any one finger.
    frame = palm_axes(p[[0, 5, 9, 13, 17]])
    features, sizes = {}, {}
    for i, name in enumerate(FINGERS):
        start = 1 + 4*i
        bones = np.diff(p[[0, start, start+1, start+2, start+3]], axis=0)
        lengths = np.linalg.norm(bones, axis=1)
        # Test each finger independently. Projected joint overlap alone is
        # common in a fist, so check the model's 3-D phalanges, not 2-D gaps.
        relative = lengths[1:]/width
        if lengths.min() < .002 or lengths.max() > .20 or relative.max() > 1.6:
            continue
        typical = (reference or {}).get(name)
        if typical is not None and np.any(abs(relative/typical-1) > .55):
            continue
        v = bones / lengths[:, None]
        angles = np.arccos(np.clip((v[1:] * v[:-1]).sum(axis=1), -1, 1))
        if max(angles[1:]) > 2.75:
            continue
        sizes[name] = relative
        angles = np.minimum(angles, [1.8, 2.2, 1.8])
        for part, angle, span in zip(SEGMENTS[name], angles, (1.45, 1.7, 1.25)):
            features[f"{name}_{part}"] = float(np.clip(angle / span, 0, 1))
        bend = angles[1:].sum() / 1.65 if i == 0 else (angles.sum() - .3) / 3.6
        features[name] = float(np.clip(bend, 0, 1))
    if not sizes:
        raise ValueError("No reliable finger bones")
    if all(f in sizes for f in FINGERS[1:]):
        features["grasp"] = sum(features[f] for f in FINGERS[1:]) / 4
    if "thumb" in sizes:
        features["opposition"] = float(np.clip(1.6 - np.linalg.norm(p[4]-p[17])/width, 0, 1))
        if "index" in sizes:
            features["pinch"] = float(np.clip(1.2 - np.linalg.norm(p[4]-p[8])/width, 0, 1))
    return frame, features, sizes


class Observation(NamedTuple):
    body: np.ndarray | None
    hand: tuple | None
    wrist_source: str
    evidence: float
    source: str
    hand_status: str
    depth_reason: str | None
    palm_depth: bool
    hand_root: dict | None = None
    palm_correction: str | None = None


class Tracker:
    def __init__(self):
        self.history = {}
        self.fingers = {}
        self.limbs = {s: Limb() for s in SIDES}
        self.directions = {s: PalmDirection() for s in SIDES}

    def associate(self, hands, wrists, pixel, stamp, use_depth, camera):
        """Only anchor a new identity to a pose wrist. Match a previously
        anchored hand by predicted motion during gaps in body recognition."""
        self.palms = {}
        self.history = {s: h for s, h in self.history.items() if stamp-h[0] < 200000}
        reasons = dict.fromkeys(SIDES, "UNMATCHED" if hands else "NO_HAND")
        matches = {}
        if len(wrists) == 2 and np.linalg.norm(wrists["left"]-wrists["right"]) < .05:
            return {}, dict.fromkeys(SIDES, "CROSSING")
        if len(hands) == 2:
            try:
                a, b = (pixel(h["landmarks"][0]) for h in hands)
                if np.linalg.norm(a-b) < .04:
                    return {}, dict.fromkeys(SIDES, "CROSSING")
            except (KeyError, IndexError, TypeError, ValueError):
                pass
        for hand in hands:
            try:
                pts = hand["landmarks"]
                uv = pixel(pts[0])
                label = hand.get("mp_label") if float(hand.get("score", 0)) >= .75 else None
                costs = []
                for side in SIDES:
                    past = self.history.get(side)
                    d = np.linalg.norm(uv-wrists[side]) if side in wrists else np.inf
                    if past is None:
                        if d <= .15:
                            costs.append((d, side, "WRIST"))
                        continue
                    t, pos, velocity, previous_label, _ = past
                    predicted = pos + velocity*min(.1, (stamp-t)*1e-6)
                    travel = np.linalg.norm(uv-predicted)
                    if travel > .16 and d > .15:
                        continue
                    penalty = .025 if label and previous_label and label != previous_label else 0.
                    cost = .65*min(d, .2) + .35*min(travel, .22) if d <= .2 else travel+.04
                    costs.append((cost+penalty, side, "WRIST" if d <= .15 else "HISTORY"))
                costs.sort()
                if not costs:
                    continue
                if len(costs) > 1 and costs[1][0]-costs[0][0] < .04:
                    reasons.update(dict.fromkeys(SIDES, "AMBIGUOUS"))
                    continue
                _, side, mode = costs[0]
                reasons[side] = "BAD_GEOMETRY"
                frame, features, sizes = palm(pts, self.fingers.get(side) if side in self.history else None)
                width = np.linalg.norm(vector(pts[5]["model_m"])-vector(pts[17]["model_m"]))
                past = self.history.get(side)
                if past and not .55 < width / past[4] < 1.8:
                    reasons[side] = "SIZE_JUMP"
                    continue
                frame, fused = palm_depth(frame, pts) if use_depth else (frame, False)
                matches.setdefault(side, []).append((uv, label, width, frame, features, pts, mode, fused, sizes))
            except (KeyError, IndexError, TypeError, ValueError):
                continue
        associated = {}
        for side, candidates in matches.items():
            if len(candidates) != 1:
                reasons[side] = "AMBIGUOUS"
                continue
            uv, label, width, frame, features, pts, mode, fused, sizes = candidates[0]
            corrected = None
            if use_depth:
                frame, corrected = self.directions[side].update(frame, pts, stamp, camera)
                fused = fused or corrected == "DEPTH_SIGN"
            root = pts[0]
            if use_depth and mode == "WRIST" and frame is not None:
                # Keep the two hand centres in the same optical frame. Hand
                # model coordinates alone have unrelated local origins.
                try:
                    origin = vector(root["camera_m"])
                    if origin[2] > 0 and root.get("depth_quality", 0.) >= .45:
                        span = np.mean([vector(pts[n]["model_m"]) for n in (5, 9, 13, 17)], axis=0)
                        length = np.linalg.norm(span-vector(root["model_m"]))
                        if .035 < length < .14:
                            forward = length*frame[:, 1]
                            if root.get("multiview") and fused:
                                # Blend only geometrically verified MCP centres.
                                # Limit their influence on the relative palm task.
                                centre = np.mean([vector(pts[n]["camera_m"]) for n in (5, 9, 13, 17)], axis=0)
                                delta = centre-origin-forward
                                if np.linalg.norm(delta) < .03:
                                    forward += .5*delta
                            self.palms[side] = origin + .6*forward
                except (KeyError, TypeError, ValueError):
                    pass
            past = self.history.get(side)
            if not past:
                self.fingers[side] = {}
            for name, scale in sizes.items():
                old = self.fingers[side].get(name, scale)
                self.fingers[side][name] = .95*old + .05*scale
            velocity = np.zeros(2)
            if past and stamp > past[0]:
                v = (uv-past[1]) / ((stamp-past[0])*1e-6)
                velocity = .6*past[2] + .4*np.clip(v, -1.5, 1.5)
                label = label or past[3]
            self.history[side] = stamp, uv, velocity, label, width
            associated[side] = (frame, features), root, uv, fused, corrected
            reasons[side] = mode
        return associated, reasons

    def observe(self, msg, field, confidence, fallback=False, basis=None):
        stamp = msg["sample_mono_us"]
        pose = msg["pose"] if msg["valid"] is True and len(msg["pose"]) == 33 else []
        hands = msg["hands"] if msg["valid"] is True else []
        aspect = float(msg["image_width"]) / msg["image_height"]
        use_depth = field == "camera_m"

        def pixel(pt):
            return vector([pt["x"] * aspect, pt["y"]], 2)

        wrists = {}
        for i, side in enumerate(SIDES):
            try:
                if pose and min(pose[15+i][k] for k in ("visibility", "presence")) >= confidence:
                    wrists[side] = pixel(pose[15+i])
            except (KeyError, TypeError, ValueError):
                pass
        associated, hand_status = self.associate(hands, wrists, pixel, stamp, use_depth, msg)
        result, reasons = {}, {}
        for i, side in enumerate(SIDES):
            hand, root, uv, fused, palm_correction = associated.get(side, (None, None, None, False, None))
            meta = msg.get("multiview")
            sources = meta.get("sources") if isinstance(meta, dict) else None
            multi = use_depth and isinstance(sources, dict) and sources.get(str(15+i)) == "MULTI"
            body, source, reason = None, "HOLD", "NO_POSE"
            wrist_source, evidence = "pose", 0.
            try:
                if pose:
                    points = [pose[j+i] for j in (11, 13, 15)]
                    reason = "LOW_CONFIDENCE"
                    if all(confidence <= pt[k] <= 1 for pt in points for k in ("visibility", "presence")):
                        if (use_depth and root and root.get("camera_m") is not None
                                and root.get("depth_quality", 0.) >= .45
                                and np.linalg.norm(uv-wrists[side]) < .08
                                and (points[2].get("camera_m") is None or points[2].get("depth_quality", 1) < .18)):
                            # The hand root is in the same rectified optical frame.
                            points[2] = dict(points[2], camera_m=root["camera_m"], depth_quality=root["depth_quality"])
                            wrist_source = "hand_depth"
                        body, source, reason = self.limbs[side].measure(points, use_depth, fallback, stamp, basis)
                        if body is not None and source == "MODEL":
                            wrist_source = "pose"
                            evidence = extension_evidence([np.zeros(3), body[1], body[0]],
                                                          [pixel(pt) for pt in points])
                if multi and body is not None and source != "MODEL":
                    # A corroborated wrist should not be displaced by a
                    # single depth patch on the palm or sleeve.
                    wrist_source = "multiview"
                if body is not None and root and side in wrists and wrist_source == "pose":
                    if source != "MODEL":
                        if root.get("depth_quality", 1) < .35:
                            raise ValueError("No reliable hand depth")
                        shift = vector(root["camera_m"]) - vector(pose[15+i]["camera_m"])
                    else:
                        span = np.linalg.norm(pixel(pose[11])-pixel(pose[12]))
                        size = np.linalg.norm(vector(pose[11]["model_m"])-vector(pose[12]["model_m"]))
                        if span < .12 or not .15 < size < .65:
                            raise ValueError("No reliable scale")
                        shift = np.r_[(uv-wrists[side])*(size/span), 0.]
                    corrected = body[0]+.7*shift
                    if (np.linalg.norm(shift) < .085 and np.linalg.norm(corrected-body[1]) > .07
                            and not folded(body[1], corrected-body[1])):
                        body[0] = corrected
                        wrist_source = "pose+hand"
            except (KeyError, TypeError, ValueError):
                pass
            if body is None:
                reasons[side] = reason
            result[side] = Observation(body, hand, wrist_source, evidence, source,
                                       hand_status[side], reason, fused,
                                       root if use_depth and not multi else None, palm_correction)
        return result, reasons


def observations(msg, field, confidence):
    return Tracker().observe(msg, field, confidence)
