"""Absolute motion and independent arm/hand tracking state."""
from pathlib import Path

import numpy as np
import yaml

from .anatomy import Anatomy, ShoulderIK, palm_basis
from .bimanual import Bimanual, palm_offset
from .human import FEATURES, SIDES
from .filters import MotionTrend, OneEuro
from .kinematics import Arm, Drives, Tree, vector
from .skeleton import HumanSkeleton, TIMEOUT_US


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
        a = cfg["arm"]
        self.arm = Arm(tree(a), a)
        filters = profile.get("filters", {})
        self.orientation = OneEuro(filters.get("palm", (1.25, .45)), angular=True)
        self.palm_trend = MotionTrend(.15)
        self.hand = Hand(tree(cfg["hand"]), cfg["hand"], filters) if "hand" in cfg else None
        self.rotation = np.asarray(a.get("camera_to_base", profile.get("camera_to_base")), dtype=float)
        if (self.rotation.shape != (3, 3) or not np.allclose(self.rotation.T @ self.rotation, np.eye(3),
                                                         atol=1e-5) or np.linalg.det(self.rotation) < 0):
            raise ValueError("camera_to_base must be a proper rotation")
        self.scale, self.radius = vector([a.get("scale", 1), a.get("radius_m", .4)], 2)
        prior = profile.get("human_prior")
        self.require_forearm = prior is not None
        flex = float(prior.get("max_flex_deg", 150)) if prior is not None else None
        self.anatomy = Anatomy(self.arm, a["anatomy"], flex) if "anatomy" in a else None
        self.shoulder_ik = (ShoulderIK(self.arm, self.anatomy, profile["shoulder_ik"])
                            if self.anatomy and "shoulder_ik" in profile else None)
        self.origin = vector(a.get("origin_m", [0, 0, 0]))
        self.palm = palm_basis(a["palm"]) if "palm" in a else np.eye(3)
        if min(self.scale, self.radius) <= 0:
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

    def reset(self):
        self.arm.reset_motion()
        if self.shoulder_ik:
            self.shoulder_ik.reset()
        self.orientation.reset()
        self.palm_trend.samples.clear()
        if self.hand:
            self.hand.reset()
        self.arm_seen = self.hand_seen = self.palm_seen = 0
        self.hand_frames = 0
        self.since = {}

    def update(self, pose, stamp, interval):
        self.pending = None
        obs = pose.observation
        if stamp-self.arm_seen >= TIMEOUT_US:
            self.arm.reset_motion()
        if stamp-self.hand_seen >= TIMEOUT_US and self.hand_frames:
            self.hand.reset()
            self.hand_frames = 0
        state = dict(pose.state, arm=False, hand=False, palm=False, source=obs.source,
                     hand_status=obs.hand_status, wrist_source=obs.wrist_source, palm_depth=obs.palm_depth)
        if obs.palm_correction:
            state["palm_correction"] = obs.palm_correction
        if obs.depth_reason and obs.body is not None:
            state["depth_rejection"] = obs.depth_reason
        # The finger path does not depend on a calibrated, visible arm.
        step = min(interval, .08)
        if obs.hand is not None:
            frame, features = obs.hand
            # During arm loss there is no forearm to validate a new palm
            # rotation. Keep finger drives independent of this guard.
            if frame is not None and (obs.body is not None or not self.require_forearm):
                state["palm_motion"] = self.palm_trend.update(frame, stamp)
                self.orientation.update(self.rotation @ frame @ self.palm.T, stamp,
                                        1.5 if state["palm_motion"] else 1.)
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
        if obs.body is not None:
            self.arm_seen = pose.sample_us
            orientation = self.orientation.value if stamp-self.palm_seen < 120000 else None
            self.solve(obs.body, obs.evidence, orientation, step, state, defer=True)
        for group in ("arm", "hand"):
            observed = pose.sample_us if group == "arm" else stamp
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
            state["command_flex_deg"] = float(np.degrees(
                self.anatomy.sign * (self.arm.q[hinge[0]] - self.anatomy.straight)))
        return state


class Mapper:
    def __init__(self, path):
        path = Path(path)
        cfg = yaml.safe_load(path.read_text())
        self.robot = cfg["robot_id"]
        # Legacy robot profiles opt into reconstruction explicitly.
        self.skeleton = HumanSkeleton({"reconstruction": False, **cfg})
        self.camera = self.skeleton.camera
        self.reference = self.skeleton.reference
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
        self.limits = {n: limits for s in self.sides.values() for n, limits in s.limits.items()}

    @property
    def fallback(self):
        return self.skeleton.fallback

    @fallback.setter
    def fallback(self, enabled):
        self.skeleton.fallback = enabled

    def process(self, msg, now, clock):
        frame = self.skeleton.process(msg, now, clock)
        if frame is None:
            return None
        if frame.restart:
            if self.pair:
                self.pair.reset()
            for side in self.sides.values():
                side.reset()
        stamp = msg["sample_mono_us"]
        tracking = {name: side.update(frame.arms[name], stamp, frame.interval)
                    for name, side in self.sides.items()}
        if self.pair:
            self.pair.apply(frame.palms, tracking, stamp, frame.interval)
        positions, mimic = {}, {}
        for name, side in self.sides.items():
            if side.pending is not None:
                side.finish(tracking[name])
            for d in (side.arm, side.hand):
                if d:
                    d.values(d.q, side.prefix, positions, mimic)
        return dict(robot_id=self.robot, coordinates=frame.field, reference_frame=frame.reference,
                    tracking=tracking, positions=positions,
                    mimic=mimic, motion_limits=self.limits, detected_hands=len(msg["hands"]),
                    valid=any(s["arm"] or s["hand"] for s in tracking.values()))
