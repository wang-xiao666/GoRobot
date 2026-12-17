"""Stateful human upper-body estimator. No robot model, IK or actuator state."""
from dataclasses import dataclass

import numpy as np

from .estimation import estimate
from .filters import BodyFilter, StillnessGate
from .human import Observation, SIDES, Tracker
from .prior import ArmPrior
from .reconstruction import ArmFit, project
from .torso import Torso
from .window import ArmGraph

TIMEOUT_US = 200_000


@dataclass
class ArmPose:
    observation: Observation
    sample_us: int
    state: dict


@dataclass
class SkeletonFrame:
    arms: dict[str, ArmPose]
    palms: dict[str, np.ndarray]
    reference: dict
    field: str
    interval: float
    restart: bool


def scores(points, field):
    """Observation quality scores, not calibrated probabilities."""
    result = []
    for p in points:
        try:
            trust = min(p["presence"], p["visibility"])
            depth = p.get("depth_quality", 1.) if field == "camera_m" else 1.
            valid = p.get(field) is not None and 0 <= trust <= 1 and 0 <= depth <= 1
            result.append(float(trust*depth) if valid else 0.)
        except (KeyError, TypeError, ValueError):
            result.append(0.)
    return result


class ArmTrack:
    def __init__(self, profile):
        self.reconstruct = profile.get("reconstruction", True)
        self.prediction_ms = profile.get("prediction_ms", 150)
        self.adaptive = profile.get("adaptive_estimation", False)
        self.lead_ms = float(profile.get("lead_ms", 0.))
        if not 0 <= self.lead_ms <= 40:
            raise ValueError("lead_ms must be between 0 and 40")
        self.frames = profile.get("startup_frames", 3)
        self.jump = float(profile.get("max_jump_m", .16))
        if not 0 < self.jump < np.inf or type(self.frames) is not int or self.frames < 1:
            raise ValueError("Invalid arm tracking settings")
        self.graph = ArmGraph() if profile.get("window_estimation") else None
        filters = profile.get("filters", {})
        self.body_filter = BodyFilter(filters)
        self.still = StillnessGate(filters.get("still_arm_m", 0.))
        cfg = profile.get("human_prior")
        self.prior = ArmPrior(cfg) if cfg is not None else None
        self.reset()

    def reset(self):
        self.fit = ArmFit(self.prediction_ms) if self.reconstruct else None
        self.arm_seen = 0
        self.reset_arm()

    def reset_arm(self):
        self.body_filter.reset()
        self.still.reset()
        if self.graph:
            self.graph.reset()
        if self.prior:
            self.prior.reset()
        self.last, self.good = None, 0
        self.pending_upper = None
        self.last_source, self.blend_until = None, 0
        self.coasting = False
        self.fresh = False

    def shoulder_jump(self, body, stamp):
        """Require a second observation for implausibly fast upper-arm turns."""
        if self.last is None or self.good < self.frames:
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

    def update(self, obs, stamp, sample, reason, limb, info, confidence, latency_us=0):
        if stamp-self.arm_seen >= TIMEOUT_US:
            self.reset_arm()
        previous_fresh, self.fresh = self.fresh, False
        predicted = sample != stamp
        body = obs.body if predicted else self.bridge(obs, stamp)
        status = "HOLD"
        if body is None:
            if self.good < self.frames:
                self.reset_arm()
        elif self.last is not None and np.max(np.linalg.norm(body-self.last, axis=1)) > self.jump:
            status = "OUTLIER"
            if self.good < self.frames:
                self.reset_arm()
        elif predicted and self.good < self.frames:
            reason = "NO_ANCHOR"
        elif not predicted and self.shoulder_jump(body, stamp):
            status, reason = "OUTLIER", "SHOULDER_JUMP"
        else:
            observation = body
            if (self.adaptive and self.fit and previous_fresh and not predicted and
                    self.good >= self.frames and self.arm_seen == self.fit.motion.stamp and
                    self.last_source == obs.source and obs.source in ("DEPTH", "FUSED") and
                    stamp >= self.blend_until and info.get("fit") == "RAW"):
                observation = estimate(self.fit.motion, body, self.last, confidence, stamp,
                                       latency_us, self.lead_ms, info)
            if self.graph:
                if predicted or info.get("fit") != "RAW" or self.coasting:
                    self.graph.reset()
                else:
                    smoothed = self.graph.update(body, stamp, confidence, obs.source, info)
                    observation = smoothed + (observation-body)
            # Do not extrapolate tracking noise as velocity if neither
            # joint is visible and the arm was stationary. A measured
            # elbow or wrist still participates in partial reconstruction.
            resting = (predicted and self.still.anchor is not None
                       and set(info.get("predicted", ())) == {"elbow", "wrist"})
            if resting:
                observation = self.still.anchor
            elif predicted or obs.source != self.last_source or info.get("fit", "RAW") != "RAW":
                self.still.reset()
            if not predicted:
                if self.coasting:
                    info["reacquired_ms"] = (stamp-self.arm_seen)//1000
                self.last, self.arm_seen, self.last_source = body, stamp, obs.source
                self.good += 1
            self.coasting = predicted
            filtered, evidence = self.body_filter.update(observation, obs.evidence, stamp)
            if self.good >= self.frames:
                if self.prior:
                    filtered = self.prior.constrain(filtered, stamp, predicted, info)
                    if filtered is None:
                        self.reset_arm()
                        info.update(status="HOLD", reason="DEGENERATE_ARM")
                        return ArmPose(obs._replace(body=None), 0, info)
                    if obs.hand is not None and obs.hand[0] is not None:
                        palm = self.prior.check_palm(obs.hand[0], filtered, stamp, info)
                        obs = obs._replace(hand=(palm, obs.hand[1]))
                if resting:
                    filtered, evidence = self.still.anchor, self.still_evidence
                elif not predicted and info.get("fit", "RAW") == "RAW":
                    # Monocular estimates have higher depth variance. Only
                    # increase the exit radius, not the threshold for motion.
                    if self.still.anchor is None:
                        self.still_evidence = evidence
                    filtered = self.still.update(body, filtered, stamp, 1.15 if obs.source == "MODEL" else 1.)
                    if self.still.anchor is not None:
                        evidence = self.still_evidence
                info["pose_still"] = self.still.anchor is not None
                if not predicted:
                    limb.accept(body, stamp)
                    if self.fit:
                        constrained = "plane_prior" in info or "flex_prior" in info
                        # Never train the motion forecast on its own lead.
                        use_prior = constrained and observation is body
                        self.fit.accept(filtered if use_prior else body, stamp, confidence)
                        if self.adaptive:
                            self.fresh = info.get("fit") == "RAW" and not constrained
                            sigma = self.fit.motion.uncertainty(stamp)
                            info["segment_sigma_m"] = sigma.round(5).tolist()
                info["status"] = "TRACKING"
                info["directed_motion"] = self.body_filter.moving and not info["pose_still"]
                return ArmPose(obs._replace(body=filtered, evidence=evidence), sample, info)
            status = "CALIBRATING"
        if self.graph:
            self.graph.reset()
        self.still.reset()
        info["status"] = status
        if reason and status != "CALIBRATING":
            info["reason"] = reason
        return ArmPose(obs._replace(body=None), 0, info)


class HumanSkeleton:
    """One session of camera observations in, a torso-relative skeleton out."""
    def __init__(self, profile=None):
        cfg = profile or {}
        self.camera = cfg.get("camera_id", "zed2i")
        self.field = cfg.get("coordinates", "auto")
        self.confidence = float(cfg.get("confidence", .55))
        self.reference = Torso(cfg.get("reference_frame", {}), self.confidence)
        if self.field not in ("auto", "camera_m", "model_m") or not 0 <= self.confidence <= 1:
            raise ValueError("Invalid coordinates or confidence")
        self.fallback = self.field == "auto" and cfg.get("model_fallback", True)
        self.arms = {name: ArmTrack(cfg) for name in cfg.get("sides", SIDES)}
        self.stream, self.stamp, self.seq = None, 0, 0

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
        restart = stream != self.stream or stamp-self.stamp >= TIMEOUT_US
        if restart:
            self.tracker = Tracker()
            self.reference.reset()
            for side in self.arms.values():
                side.reset()
        basis, reference = self.reference.update(msg, field, self.fallback)
        usable = reference["status"] not in ("HOLD", "ALIGNING")
        observations, reasons = self.tracker.observe(msg, field, self.confidence, self.fallback, basis)
        interval = 1/60 if restart else (stamp-self.stamp)*1e-6
        arms = {}
        for name, track in self.arms.items():
            obs, sample, info = observations[name], stamp, {}
            if track.fit and usable:
                try:
                    obs, sample, info = track.fit.refine(msg, name, obs, self.confidence,
                                                         field, self.fallback, basis)
                except (KeyError, IndexError, TypeError, ValueError, ArithmeticError):
                    info["fit"] = "UNAVAILABLE"
            limb = self.tracker.limbs[name]
            reason = reasons.get(name)
            if not usable:
                obs, reason = obs._replace(body=None), "TORSO_"+reference["status"]
            elif obs.body is not None:
                obs = obs._replace(body=obs.body @ basis)
            if obs.hand is not None:
                frame, features = obs.hand
                local = basis.T @ frame if usable and frame is not None else None
                obs = obs._replace(hand=(local, features))
            if sample != stamp and now-sample >= TIMEOUT_US:
                obs, reason = obs._replace(body=None), "PREDICTION_EXPIRED"
                info["fit"] = "HOLD"
            follow = False
            if track.graph and obs.source == "MODEL" and msg["valid"] and len(msg["pose"]) == 33:
                try:
                    a, b, l, r = [msg["pose"][k] for k in (11, 12, 15, 16)]
                    width = abs(a["x"]-b["x"])
                    follow = (width > .07 and abs(l["x"]-r["x"]) < .65*width and
                              min(l["visibility"], r["visibility"]) >= self.confidence)
                except (KeyError, TypeError):
                    pass
            if sample == stamp and obs.body is not None and not limb.confirm(obs.body, obs.source, stamp, follow):
                obs, reason = obs._replace(body=None), "POSE_CONFLICT"
            i = int(name == "right")
            points = ([msg["pose"][k+i] for k in (11, 13, 15)]
                      if msg["valid"] and len(msg["pose"]) == 33 else [{}, {}, {}])
            quality = scores(points, "model_m" if obs.source == "MODEL" else field)
            trust = [min(quality[:2]), min(quality[1:])]
            arm = track.update(obs, stamp, sample, reason, limb, info, trust, now-stamp)
            self.describe(arm, points, quality, basis, msg, track)
            arms[name] = arm
        palms = {k: basis.T @ point for k, point in self.tracker.palms.items()}
        self.stream, self.stamp, self.seq = stream, stamp, seq
        return SkeletonFrame(arms, palms, reference, field, interval, restart)

    @staticmethod
    def describe(arm, points, quality, basis, msg, track):
        info = arm.state
        obs = arm.observation
        body = obs.body
        names = ("shoulder", "elbow", "wrist")
        joints = {}
        for i, key in enumerate(names):
            score = quality[i]
            kind = "FUSED" if obs.source in ("MODEL", "FUSED") or score < .5 else "OBSERVED"
            if body is None:
                kind = "HOLD"
            elif key in info.get("predicted", ()):
                kind = "PREDICTED"
                score = max(0., 1.-info["prediction_ms"]/max(1., track.prediction_ms))
            elif key == "elbow" and info.get("fit") == "REBUILT":
                kind, score = "REBUILT", min(quality[0], quality[2])
            joints[key] = dict(status=kind, confidence=round(score, 3))
        info["joints"] = joints
        if body is None:
            return
        info["body_m"] = body.tolist()
        root = points[0].get("camera_m")
        k = msg.get("intrinsics")
        if root is not None and k and obs.source != "MODEL":
            try:
                optical = body @ basis.T + root
                size = np.array([msg["image_width"], msg["image_height"]])
                for j, key in enumerate(("wrist", "elbow")):
                    if joints[key]["status"] in ("REBUILT", "PREDICTED") and optical[j, 2] > .05:
                        uv = project(optical[j], k, size)
                        if np.all((uv >= 0) & (uv <= 1)):
                            joints[key]["uv"] = uv.tolist()
            except (KeyError, TypeError, ValueError, ArithmeticError):
                pass
