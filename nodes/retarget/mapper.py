"""Absolute motion and independent arm/hand tracking state."""
from pathlib import Path

import numpy as np
import yaml

from .anatomy import Anatomy, ShoulderIK, palm_basis
from .bimanual import Bimanual, palm_offset
from .cooperative import refine
from .human import FEATURES, SIDES
from .filters import MotionTrend, OneEuro, StillnessGate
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
        # Frobenius distance between rotations is 2*sqrt(2)*sin(angle/2).
        angle = np.radians(filters.get("still_palm_deg", 0.))
        if not 0 <= angle <= np.pi:
            raise ValueError("still_palm_deg must be in [0, 180]")
        self.palm_gate = StillnessGate(2*np.sqrt(2)*np.sin(angle/2), angular=True)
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
        self.palm_gate.reset()
        self.palm_target = None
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
                raw = self.rotation @ frame @ self.palm.T
                filtered = self.orientation.update(raw, stamp, 1.5 if state["palm_motion"] else 1.)
                self.palm_target = self.palm_gate.update(raw, filtered, stamp)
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
        if not state["palm"]:
            self.palm_gate.reset()
        state["palm_still"] = self.palm_gate.anchor is not None
        if state["palm_still"]:
            state["palm_motion"] = False
        if obs.body is not None:
            self.arm_seen = pose.sample_us
            orientation = self.palm_target if stamp-self.palm_seen < 120000 else None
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


ALGORITHMS = ("classic", "estimate", "predict", "coupled", "advanced", "horizon")


class Mapper:
    def __init__(self, path, algorithm="classic"):
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown retarget algorithm {algorithm}")
        self.algorithm = algorithm
        path = Path(path)
        cfg = yaml.safe_load(path.read_text())
        self.robot = cfg["robot_id"]
        cfg["window_estimation"] = algorithm == "horizon"
        cfg["adaptive_estimation"] = algorithm in ("estimate", "predict", "advanced", "horizon")
        cfg["lead_ms"] = cfg.get("lead_ms", 30.) if algorithm in ("predict", "advanced", "horizon") else 0.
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

        self.controller = None
        if algorithm == "horizon":
            if self.robot != "aviator" or self.pair is None:
                raise ValueError("horizon requires the two AVIATOR arms and the matching MJCF")
            from .horizon import JointMPC
            self.controller = JointMPC(self, path.parent/cfg["collision_model"])
            self.cached = None
            self.control_time = 0
            self.last_targets = {}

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
        return self.control(msg, frame, now)

    def bridge_crossing(self, tracking, now):
        # Work with independent wrist/elbow goals, before pair corrections.
        # A transient disagreement may coast, but never renew the sample.
        for key, side in self.sides.items():
            state = tracking[key]
            if state["arm"]:
                self.last_targets[key] = state["arm_sample_us"], side.pending, state["clipped"]
                continue
            if not self.pair.crossing.active or key not in self.last_targets:
                continue
            if state.get("reason") not in ("TORSO_ALIGNING", "POSE_CONFLICT", "SHOULDER_JUMP"):
                self.last_targets.pop(key)
                continue
            stamp, pending, clipped = self.last_targets[key]
            if now-stamp >= 150000:
                continue
            side.pending = pending
            state.update(arm=True, arm_sample_us=stamp, status="COASTING", fit="PREDICTED",
                         source="PREDICTED", clipped=clipped, wrist_goal_m=pending[0].tolist(),
                         prediction_ms=(now-stamp)//1000, crossing_coast=True)

    def control(self, msg, frame, now):
        if now-msg["sample_mono_us"] >= TIMEOUT_US:
            return None
        fresh = frame is not None
        if fresh:
            if frame.restart:
                if self.pair:
                    self.pair.reset()
                for side in self.sides.values():
                    side.reset()
            stamp = msg["sample_mono_us"]
            tracking = {name: side.update(frame.arms[name], stamp, frame.interval)
                        for name, side in self.sides.items()}
            if self.pair:
                self.pair.crossing.observe(msg)
                if self.controller:
                    if frame.restart:
                        self.last_targets.clear()
                    self.bridge_crossing(tracking, now)
                self.pair.apply(frame.palms, tracking, stamp, frame.interval)
            if self.controller:
                self.cached = frame, tracking
        else:
            frame, tracking = self.cached
        if self.controller:
            # Only rerun IK. Observations, palm association, fingers and the
            # graph advance exactly once per source frame.
            tracking = {key: dict(x) for key, x in tracking.items()}
            dt = min(.015, max(.001, (now-self.control_time)*1e-6))
            self.control_time = now
            for key, side in self.sides.items():
                state = tracking[key]
                for group in ("arm", "hand"):
                    ttl = 150000 if group == "arm" and state.get("crossing_coast") else TIMEOUT_US-15000
                    if now-state[group+"_sample_us"] >= ttl:
                        state[group] = False
                if not state["arm"]:
                    side.pending = None
                elif side.pending is not None:
                    side.pending = (*side.pending[:-1], dt)
        for name, side in self.sides.items():
            if side.pending is not None:
                side.finish(tracking[name])
        if self.pair and self.algorithm in ("coupled", "advanced", "horizon"):
            refine(self.pair, tracking)
        command = None
        extra = {}
        if self.controller:
            command, blocked = self.controller.control(tracking, now, fresh and frame.restart)
            extra = dict(control_mono_us=now, collision_hold=blocked,
                         feedback_used=self.controller.feedback_used)
        positions, mimic = {}, {}
        offset = 0
        for side in self.sides.values():
            for d in (side.arm, side.hand):
                if d:
                    q = d.q if command is None else command[offset:offset+len(d.q)]
                    d.values(q, side.prefix, positions, mimic)
                    offset += len(d.q)
        return dict(robot_id=self.robot, coordinates=frame.field, reference_frame=frame.reference,
                    tracking=tracking, positions=positions,
                    mimic=mimic, motion_limits=self.limits, detected_hands=len(msg["hands"]),
                    valid=any(s["arm"] or s["hand"] for s in tracking.values()), **extra)
