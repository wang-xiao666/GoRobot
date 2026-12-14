"""Absolute motion and independent arm/hand tracking state."""
from pathlib import Path

import numpy as np
import yaml

from .anatomy import Anatomy, ShoulderIK, palm_basis
from .bimanual import Bimanual, palm_offset
from .human import FEATURES, SIDES, Tracker
from .filters import BodyFilter, OneEuro
from .kinematics import Arm, Drives, Tree, vector
from .reconstruction import ArmFit
from .torso import Torso

TIMEOUT_US = 200_000


class Hand(Drives):
    def __init__(self, tree, cfg, filters):
        super().__init__(tree.subtree(cfg["base"]))
        specs = cfg["joints"]
        if set(specs) != set(self.names):
            raise ValueError(f"Missing or extra hand drives: {set(self.names) ^ set(specs)}")
        self.features = []
        self.open, self.closed = self.low.copy(), self.high.copy()
        for i, name in enumerate(self.names):
            spec = specs[name]
            if isinstance(spec, str):
                spec = {"feature": spec}
            if spec["feature"] not in FEATURES:
                raise ValueError(f"Unknown feature for {name}")
            self.features.append(spec["feature"])
            self.open[i], self.closed[i] = vector([spec.get("open", self.low[i]),
                                                   spec.get("closed", self.high[i])], 2)
            if not all(self.low[i] <= v <= self.high[i] for v in (self.open[i], self.closed[i])):
                raise ValueError(f"Hand range outside URDF limits for {name}")
        self.q = self.open.copy()

        self.filters = [OneEuro(filters.get("thumb" if name.startswith("thumb") or name == "opposition"
                                            else "finger", (1.6, 2.))) for name in self.features]
        self.deadband = float(filters.get("deadband", .025))
        if not 0 <= self.deadband < .5:
            raise ValueError("Invalid finger deadband")
        self.held = None

    def reset(self):
        self.held = None
        for f in self.filters:
            f.reset()

    def update(self, features, dt, stamp):
        valid = np.array([n in features for n in self.features])
        ratios = np.array([f.update(features[n], stamp) if n in features else 0.
                           for f, n in zip(self.filters, self.features)])
        if self.held is None:
            self.held = ratios
        else:
            self.held = np.where(valid & (abs(ratios-self.held) >= self.deadband), ratios, self.held)
        target = self.open + (self.closed-self.open)*self.held
        self.q += valid*np.clip(target-self.q, -dt*self.speed, dt*self.speed)
        self.q = np.clip(self.q, self.low, self.high)
        return bool(valid.any())


class Side:
    def __init__(self, profile, cfg, tree):
        self.prefix = cfg.get("prefix", "")
        self.reconstruct = profile.get("reconstruction", False)
        a = cfg["arm"]
        self.arm = Arm(tree(a), a)
        filters = profile.get("filters", {})
        self.body_filter = BodyFilter(filters)
        self.orientation = OneEuro(filters.get("palm", (1.25, .45)), angular=True)
        self.hand = Hand(tree(cfg["hand"]), cfg["hand"], filters) if "hand" in cfg else None
        self.rotation = np.asarray(a.get("camera_to_base", profile.get("camera_to_base")), dtype=float)
        if (self.rotation.shape != (3, 3) or not np.allclose(self.rotation.T @ self.rotation, np.eye(3),
                                                         atol=1e-5) or np.linalg.det(self.rotation) < 0):
            raise ValueError("camera_to_base must be a proper rotation")
        self.scale, self.radius, self.jump = vector([
            a.get("scale", 1), a.get("radius_m", .4), profile.get("max_jump_m", .16)])
        self.frames = profile.get("startup_frames", 3)
        self.anatomy = Anatomy(self.arm, a["anatomy"]) if "anatomy" in a else None
        self.shoulder_ik = (ShoulderIK(self.arm, self.anatomy, profile["shoulder_ik"])
                            if self.anatomy and "shoulder_ik" in profile else None)
        self.origin = vector(a.get("origin_m", [0, 0, 0]))
        self.palm = palm_basis(a["palm"]) if "palm" in a else np.eye(3)
        if (min(self.scale, self.radius, self.jump) <= 0 or
                type(self.frames) is not int or self.frames < 1):
            raise ValueError("Invalid motion settings")
        orientation, elbow = vector([a.get("orientation_weight", .07), a.get("elbow_weight", .12)], 2)
        if min(orientation, elbow) < 0:
            raise ValueError("Negative IK weight")
        self.weights = np.repeat([1., orientation, elbow], 3)
        self.limits = {}
        for group, drive, default in (("arm", self.arm, [150, 8500]), ("hand", self.hand, [85, 6000])):
            if drive:
                accel, jerk = vector(profile.get("trajectory", {}).get(group, default), 2)
                if min(accel, jerk) <= 0:
                    raise ValueError("Invalid trajectory limits")
                for n, speed in zip(drive.names, drive.speed):
                    self.limits[self.prefix+n] = [float(speed), float(accel), float(jerk)]
        self.reset()

    def reset_arm(self):
        self.body_filter.reset()
        self.last, self.good = None, 0
        self.pending_upper = None
        self.last_source, self.blend_until = None, 0
        self.arm.reset_motion()

    def shoulder_jump(self, body, stamp):
        """Require a second observation for implausibly fast upper-arm turns."""
        if self.shoulder_ik is None or self.last is None or self.good < self.frames:
            return False
        dt = (stamp-self.arm_seen)*1e-6
        prev, now = self.last[1], body[1]
        scale = np.linalg.norm(prev)*np.linalg.norm(now)
        pending, self.pending_upper = self.pending_upper, None
        if scale > 1e-8 and prev @ now >= scale*np.cos(np.radians(9+270*dt)):
            return False
        if pending is not None and stamp-pending[0] < 100000:
            scale = np.linalg.norm(pending[1])*np.linalg.norm(now)
            if scale > 1e-8 and pending[1] @ now >= scale*np.cos(np.radians(12)):
                return False
        self.pending_upper = stamp, now
        return True

    def bridge(self, obs, stamp):
        # Blend only a source change. Keep the normal outlier gate for
        # discontinuities in a stream that has not changed coordinate source.
        body = obs.body
        if self.last is None or body is None:
            return body
        if (obs.source == "MODEL") != (self.last_source == "MODEL"):
            self.blend_until = stamp + 180000
        if stamp < self.blend_until:
            shift = body - self.last
            distance = float(np.max(np.linalg.norm(shift, axis=1)))
            if distance > .45:
                return body
            dt = (stamp - self.arm_seen)*1e-6
            gain = min(1-np.exp(-dt/.045), .75*self.jump / max(distance, 1e-8))
            return self.last + gain*shift
        return body

    def reset(self):
        self.reset_arm()
        if self.shoulder_ik:
            self.shoulder_ik.reset()
        self.fit = ArmFit() if self.reconstruct else None
        self.orientation.reset()
        if self.hand:
            self.hand.reset()
        self.arm_seen = self.hand_seen = self.palm_seen = 0
        self.hand_frames = 0
        self.since = {}

    def update(self, obs, stamp, interval, reason, sample=None):
        self.pending = None
        predicted = sample is not None and sample != stamp
        if stamp-self.arm_seen >= TIMEOUT_US:
            self.reset_arm()
        if stamp-self.hand_seen >= TIMEOUT_US and self.hand_frames:
            self.hand.reset()
            self.hand_frames = 0
        state = dict(arm=False, hand=False, palm=False, status="HOLD", source=obs.source,
                     hand_status=obs.hand_status, wrist_source=obs.wrist_source, palm_depth=obs.palm_depth)
        if obs.depth_reason and obs.body is not None:
            state["depth_rejection"] = obs.depth_reason
        # The finger path does not depend on a calibrated, visible arm.
        step = min(interval, .08)
        if obs.hand is not None:
            frame, features = obs.hand
            if frame is not None:
                self.orientation.update(self.rotation @ frame @ self.palm.T, stamp)
                self.palm_seen = stamp
                state["palm"] = True
            if self.hand:
                self.hand_seen = stamp
                self.hand_frames += 1
                if self.hand_frames >= 2:
                    state["hand"] = self.hand.update(features, step, stamp)
                    state["held_features"] = [n for n in self.hand.features if n not in features]
                    if state["held_features"]:
                        state["hand_status"] = "PARTIAL" if state["hand"] else "BAD_GEOMETRY"
                else:
                    state["hand_status"] = "ACQUIRING"
            else:
                state["hand_status"] = "DISABLED"
        body = obs.body if predicted else self.bridge(obs, stamp)
        if body is None:
            state["reason"] = reason
            if self.good < self.frames:
                self.reset_arm()
        elif self.last is not None and np.max(np.linalg.norm(body-self.last, axis=1)) > self.jump:
            state["status"] = "OUTLIER"
            if self.good < self.frames:
                self.reset_arm()
        elif predicted and self.good < self.frames:
            state["reason"] = "NO_ANCHOR"
        elif not predicted and self.shoulder_jump(body, stamp):
            state.update(status="OUTLIER", reason="SHOULDER_JUMP")
        else:
            if not predicted:
                self.last, self.arm_seen, self.last_source = body, stamp, obs.source
                self.good += 1
            filtered, evidence = self.body_filter.update(body, obs.evidence, stamp)
            if self.good < self.frames:
                state["status"] = "CALIBRATING"
            else:
                orientation = self.orientation.value if stamp-self.palm_seen < 120000 else None
                self.solve(filtered, evidence, orientation, step, state, defer=True)
                if self.fit and state["arm"] and not predicted:
                    self.fit.accept(body, stamp)
        for group in ("arm", "hand"):
            observed = sample if group == "arm" and predicted else stamp
            state[group+"_sample_us"] = observed if state[group] else 0
            if state[group]:
                if group in self.since:
                    state[group+"_recovered_ms"] = (stamp-self.since.pop(group))//1000
            else:
                start = self.since.setdefault(group, stamp)
                state[group+"_lost_ms"] = (stamp-start)//1000
        return state

    def solve(self, filtered, evidence, orientation, dt, state, defer=False):
        wrist, elbow = filtered @ self.rotation.T
        hinge = None
        if self.anatomy:
            try:
                goal, e_goal, hinge = self.anatomy.targets(wrist, elbow, self.arm, state, evidence)
            except ValueError:
                state["reason"] = "DEGENERATE_ARM"
                return state
        else:
            wrist *= self.scale
            dist = np.linalg.norm(wrist)
            goal = self.origin + wrist * (self.radius / dist if dist > self.radius else 1.)
            e_goal = self.origin + self.scale * elbow if self.arm.elbow else None
            state.update(wrist_goal_m=goal.tolist(), clipped=bool(dist > self.radius))
        self.pending = goal, e_goal, hinge, orientation, dt
        state.update(arm=True, status="TRACKING")
        if not defer:
            self.finish(state)
        return state

    def finish(self, state):
        goal, e_goal, hinge, orientation, dt = self.pending
        point = self.anatomy.wrist if self.anatomy else None
        if self.shoulder_ik:
            error = self.shoulder_ik.solve(self.arm, goal, orientation, e_goal, dt, self.weights, hinge, state)
        else:
            error = self.arm.solve(goal, orientation, e_goal, dt, self.weights, point, hinge)
        state["wrist_error_m"] = error
        if hinge is not None:
            state["command_flex_deg"] = float(np.degrees(abs(self.arm.q[hinge[0]] - self.anatomy.straight)))
        return state


class Mapper:
    def __init__(self, path):
        path = Path(path)
        cfg = yaml.safe_load(path.read_text())
        self.robot, self.camera = cfg["robot_id"], cfg.get("camera_id", "zed2i")
        self.field = cfg.get("coordinates", "auto")
        self.confidence = float(cfg.get("confidence", .55))
        self.reference = Torso(cfg.get("reference_frame", {}), self.confidence)
        if self.field not in ("auto", "camera_m", "model_m") or not 0 <= self.confidence <= 1:
            raise ValueError("Invalid coordinates or confidence")
        trees = {}

        def tree(part):
            file = path.parent / (part.get("urdf") or cfg["urdf"])
            if file not in trees:
                trees[file] = Tree(file)
            return trees[file]

        if not cfg["sides"] or not set(cfg["sides"]) <= set(SIDES):
            raise ValueError("Specify left and/or right")
        self.sides = {s: Side(cfg, side, tree) for s, side in cfg["sides"].items()}
        self.pair = None
        paired = cfg.get("bimanual")
        if paired and all(k in self.sides and self.sides[k].shoulder_ik and self.sides[k].hand for k in SIDES):
            parts = [cfg["sides"][k] for k in SIDES]
            if (parts[0]["arm"]["base"] == parts[1]["arm"]["base"] and
                    np.allclose(self.sides["left"].rotation, self.sides["right"].rotation)):
                offsets = [palm_offset(self.sides[k], tree(part["hand"]), part["hand"]["base"],
                                       paired["palm_links"][k]) for k, part in zip(SIDES, parts)]
                self.pair = Bimanual(paired, self.sides, offsets)
        names = [s.prefix+n for s in self.sides.values() for d in (s.arm, s.hand) if d for n in d.relations]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate output joint names, specify a unique side prefix")
        self.stream, self.stamp, self.seq = None, 0, 0
        self.fallback = self.field == "auto" and cfg.get("model_fallback", True)
        self.limits = {n: limits for s in self.sides.values() for n, limits in s.limits.items()}

    def process(self, msg, now, clock):
        stamp, seq = msg["sample_mono_us"], msg["sequence"]
        if (msg["msg_type"] != "CameraSkeleton" or msg["version"] != "1.0" or
                msg["publisher_id"] != "zed2i" or msg["camera_id"] != self.camera or
                msg["clock_id"] != clock or type(stamp) is not int or type(seq) is not int or
                not 0 <= now-stamp < TIMEOUT_US or stamp <= self.stamp or seq < 1):
            return None
        stream = (msg["session_id"], msg["source"])
        if stream == self.stream and seq <= self.seq:
            return None
        field = self.field
        if field == "auto":
            field = "camera_m" if msg["source"] in ("zed2i", "svo") else "model_m"
        if stream != self.stream or stamp - self.stamp >= TIMEOUT_US:
            self.tracker = Tracker()
            self.reference.reset()
            if self.pair:
                self.pair.reset()
            for side in self.sides.values():
                side.reset()
        basis, reference = self.reference.update(msg, field, self.fallback)
        usable = reference["status"] not in ("HOLD", "ALIGNING")
        obs, reasons = self.tracker.observe(msg, field, self.confidence, self.fallback, basis)
        interval = (stamp-self.stamp)*1e-6 if self.stamp and stream == self.stream else 1/60
        tracking, positions, mimic = {}, {}, {}
        for name, side in self.sides.items():
            observation, sample, info = obs[name], stamp, {}
            if side.fit and usable:
                try:
                    observation, sample, info = side.fit.refine(msg, name, observation, self.confidence,
                                                                field, self.fallback, basis)
                except (KeyError, IndexError, TypeError, ValueError, ArithmeticError):
                    info["fit"] = "UNAVAILABLE"
            limb = self.tracker.limbs[name]
            reason = reasons.get(name)
            # Reprojection and optical wrist fusion above need the original
            # camera frame. Filtering and IK below share the torso frame.
            if not usable:
                observation = observation._replace(body=None)
                reason = "TORSO_" + reference["status"]
            elif observation.body is not None:
                observation = observation._replace(body=observation.body @ basis)
            if observation.hand is not None:
                frame, features = observation.hand
                local = basis.T @ frame if usable and frame is not None else None
                observation = observation._replace(hand=(local, features))
            if (side.shoulder_ik and sample == stamp and observation.body is not None and
                    not limb.confirm(observation.body, observation.source, stamp)):
                observation = observation._replace(body=None)
                reason = "POSE_CONFLICT"
            tracking[name] = side.update(observation, stamp, interval, reason, sample)
            tracking[name].update(info)
            if tracking[name]["arm"] and sample == stamp:
                limb.accept(side.last, stamp)
        if self.pair:
            palms = {k: basis.T @ point for k, point in self.tracker.palms.items()}
            self.pair.apply(palms, tracking, stamp, interval)
        for name, side in self.sides.items():
            if side.pending is not None:
                side.finish(tracking[name])
            for d in (side.arm, side.hand):
                if d:
                    d.values(d.q, side.prefix, positions, mimic)
        self.stream, self.stamp, self.seq = stream, stamp, seq
        return dict(robot_id=self.robot, coordinates=field, reference_frame=reference,
                    tracking=tracking, positions=positions,
                    mimic=mimic, motion_limits=self.limits, detected_hands=len(msg["hands"]),
                    valid=any(s["arm"] or s["hand"] for s in tracking.values()))
