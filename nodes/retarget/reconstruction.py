"""Human arm constraints in shoulder-relative optical axes, before robot IK."""
from collections import deque

import numpy as np

from .fusion import MAX_FLEX, chain, folded, projection, quality
from .kinematics import vector
from .memory import MotionMemory

# Sample a circle of possible elbows, followed by a local angular refinement.
_ANGLES = np.arange(96)*(2*np.pi/96)
_CIRCLE = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES)))


def project(points, intrinsics, size):
    k = intrinsics
    return (points[..., :2] / np.maximum(.05, points[..., 2:]) *
            [k["fx"], k["fy"]] + [k["cx"], k["cy"]]) / size


def fit_elbow(lengths, wrist, prior, model, optical, weight, image):
    """Minimize cues on the intersection of the two bone-length spheres."""
    a, b = lengths
    d = np.linalg.norm(wrist)
    if not max(.04, abs(a-b)) < d < a+b+.08:
        return None
    axis = wrist/d
    # Limit extreme folds to 160 degrees. Near full extension there is
    # only one solution, so do not try to normalize a zero plane normal.
    d = np.clip(d, np.sqrt(a*a+b*b+2*a*b*np.cos(MAX_FLEX)), a+b)
    center = (a*a+d*d-b*b)/(2*d)
    radius = np.sqrt(max(0., a*a-center*center))
    if radius < 1e-6:
        return np.array([d*axis, a*axis])
    if prior is None and model is None and (optical is None or weight <= 0.):
        return None
    x = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    x /= np.linalg.norm(x)
    circle = center*axis + radius*(_CIRCLE @ np.array([x, np.cross(axis, x)]))
    cost = np.zeros(len(circle))
    for pt, gain in ((prior, 1.8*(1.-weight)+.25), (model, .65), (optical, 3.*weight)):
        if pt is not None:
            cost += gain*np.sum((circle-pt)**2, axis=1)
    if image is not None:
        shoulder, uv, k, size = image
        residual = (project(circle+shoulder, k, size)-uv)*size
        cost += 1.5*weight*np.sum((residual*shoulder[2]/[k["fx"], k["fy"]])**2, axis=1)
    i = int(cost.argmin())
    left, right = cost[i-1], cost[(i+1) % len(cost)]
    offset = .5*(left-right)/max(1e-12, left+right-2*cost[i])
    theta = _ANGLES[i] + offset*2*np.pi/len(cost)
    elbow = center*axis + radius*(np.cos(theta)*x + np.sin(theta)*np.cross(axis, x))
    return np.array([d*axis, elbow])


class ArmFit:
    def __init__(self, prediction_ms=150):
        self.history = deque(maxlen=35)
        self.body = None
        self.motion = MotionMemory(prediction_ms)
        self.stamp = self.learned = 0

    def accept(self, body, stamp, confidence=(1., 1.)):
        self.motion.update(body, stamp, confidence)
        self.stamp, self.body = stamp, body.copy()

    def predict(self, stamp):
        return self.motion.forecast(stamp)

    def hand_anchor(self, obs, pts, lengths, basis, stamp, info):
        """Validate a separately tracked hand against the recent 3-D arm."""
        root = obs.hand_root
        if root is None or obs.wrist_source == "hand_depth":
            return None
        quality_hand = root.get("depth_quality", 0.)
        if not .30 <= quality_hand <= 1. or quality(pts[:1]) < .45:
            return None
        anchors = chain([pts[0], root], "camera_m")
        prior = self.predict(stamp)
        # A short torso realignment can outlast prediction. A previous
        # pose may then validate a fresh hand measurement, never coast.
        if prior is None or len(self.motion.window) < 3:
            if stamp-self.stamp > 350000 or quality_hand < .55:
                return None
            prior = self.body
        if anchors is None or prior is None:
            return None
        if basis is not None:
            prior = prior @ basis.T
        wrist = anchors[1]-anchors[0]
        if np.linalg.norm(wrist-prior[0]) > .08:
            return None
        if obs.body is not None:
            # Keep normal fusion for small differences and genuine motion.
            if (np.linalg.norm(wrist-obs.body[0]) < .07 or
                    np.linalg.norm(obs.body[0]-prior[0]) < np.linalg.norm(wrist-prior[0])+.04):
                return None
        pair = chain(pts[:2], "camera_m")
        if pair is not None and quality(pts[:2]) >= .35:
            upper = pair[1]-pair[0]
            lower = wrist-upper
            sizes = np.linalg.norm([upper, lower], axis=1)
            if (np.max(abs(sizes/lengths-1)) <= .25 and not folded(upper, lower)
                    and np.linalg.norm(upper-prior[1]) <= .09):
                return obs._replace(body=np.array([wrist, upper]), source="FUSED",
                                    wrist_source="hand_anchor", evidence=0.)
        # With unreliable elbow depth, require a live model elbow and a
        # better hand measurement before reconstructing on the length spheres.
        model = chain(pts[:2], "model_m")
        if (model is None or obs.body is None or quality_hand < .55
                or (obs.source != "MODEL" and np.linalg.norm(obs.body[0]-wrist) < .12)
                or not .25 < np.linalg.norm(wrist)/sum(lengths) < .92):
            return None
        solved = fit_elbow(lengths, wrist, prior[1], model[1]-model[0], None, 0., None)
        if solved is None or np.linalg.norm(solved[1]-prior[1]) > .09:
            return None
        info["fit"] = "REBUILT"
        return obs._replace(body=solved, source="FUSED", wrist_source="hand_anchor", evidence=0.)

    def partial(self, pts, visible, field, basis, stamp, info):
        """Coast only from a recent observed skeleton, with a live shoulder."""
        if (len(self.motion.window) < 3 or chain(pts[:1], field) is None or
                (field == "camera_m" and not .4 <= quality(pts[:1]) <= 1.)):
            return None
        lengths = np.median(self.motion.window, axis=0)
        prior = self.motion.forecast(stamp, lengths)
        if prior is None or not np.all((lengths > .09) & (lengths < .56)):
            return None
        if basis is not None:
            prior = prior @ basis.T
        anchors = chain(pts[:2], field) if visible[1] else None
        if anchors is not None and (field == "model_m" or quality(pts[:2]) >= .4):
            upper = anchors[1]-anchors[0]
            size = np.linalg.norm(upper)
            if abs(size/lengths[0]-1) < .25 and np.linalg.norm(upper-prior[1]) < .09:
                # Follow the measured elbow, carrying the predicted forearm.
                prior += upper*(lengths[0]/size)-prior[1]
            else:
                visible[1] = False
        else:
            visible[1] = False
        # A velocity extrapolation is ambiguous when it folds the forearm
        # back through the upper arm. Stop at the geometric solver's limit.
        u, v = prior[1], prior[0]-prior[1]
        if folded(u, v):
            return None
        # A large covariance means the last measurements did not constrain
        # velocity adequately. Do not continue an unobserved swing.
        sigma = self.motion.uncertainty(stamp)
        if np.max(sigma) > .105:
            return None
        info.update(fit="PREDICTED", prediction_ms=(stamp-self.stamp)//1000,
                    predicted=["wrist"] if visible[1] else ["elbow", "wrist"],
                    lengths_m=lengths.tolist(), segment_sigma_m=sigma.tolist())
        return prior

    def occlusions(self, msg, pts, basis, stamp):
        """Detect a nearer surface overlapping the projected elbow or wrist."""
        prior = self.predict(stamp)
        xyz = chain(pts, "camera_m")
        if prior is None or xyz is None or not msg.get("intrinsics") or quality(pts[:1]) < .4:
            return []
        size = np.array([msg["image_width"], msg["image_height"]])
        predicted = xyz[0]+(prior @ basis.T if basis is not None else prior)
        depth_residual = predicted[:, 2]-xyz[[2, 1], 2]
        if max(depth_residual) < .085:
            return []
        blocked = []
        for j, name in enumerate(("wrist", "elbow")):
            if depth_residual[j] < .085:
                continue
            uv = project(predicted[j], msg["intrinsics"], size)
            pt = pts[2-j]
            # Depth alone is ambiguous during fast forward motion. Require
            # both image overlap and another joint on that foreground layer.
            if np.linalg.norm((uv-[pt["x"], pt["y"]])*size) > .085*size[1]:
                continue
            for other in msg["pose"][11:17]:
                if other is pt or other.get("camera_m") is None:
                    continue
                if (abs(vector(other["camera_m"])[2]-xyz[2-j, 2]) < .055 and
                        np.linalg.norm((uv-[other["x"], other["y"]])*size) < .085*size[1]):
                    blocked.append(name)
                    break
        return blocked

    def lengths(self, msg, side, points, visible, optical, screen, stamp):
        supplied = msg.get("arm_lengths_m", {})
        if not isinstance(supplied, dict):
            raise ValueError("Invalid arm calibration")
        guided = supplied.get(side)
        if guided is not None:
            guided = vector(guided, 2)
            if not np.all((guided >= .13) & (guided <= .50)):
                raise ValueError("Invalid calibrated bone lengths")

        # Keep measuring even after a guided calibration. Stereo samples the
        # surface of sleeves and hands, not the underlying joint centres.
        if stamp-max(self.learned, self.stamp) > 1000000:
            self.history.clear()
        if visible and optical is not None:
            optical_bones = np.diff(optical, axis=0)
            sizes = np.linalg.norm(optical_bones, axis=1)
            reliable = min(screen) > .75
            if not reliable and quality(points) >= .65:
                # A short projection can still have an excellent 3-D vector.
                model = chain(points, "model_m")
                if model is not None:
                    model_bones = np.diff(model, axis=0)
                    model_sizes = np.linalg.norm(model_bones, axis=1)
                    cosine = np.sum(optical_bones*model_bones, axis=1)/np.maximum(sizes*model_sizes, 1e-8)
                    reliable = (min(cosine) > .93 and
                                max(abs(sizes/np.maximum(model_sizes, 1e-6)-1)) < .35)
            if (reliable and all(.45 <= p.get("depth_quality", 0) <= 1 for p in points)
                    and np.all((sizes > .13) & (sizes < .50))
                    and (len(self.history) < 8 or max(abs(sizes/np.median(self.history, axis=0)-1)) < .22)):
                self.history.append(sizes)
                self.learned = stamp
        if len(self.history) >= 8:
            median = np.median(self.history, axis=0)
            if np.max(np.median(abs(self.history/median-1), axis=0)) < .08:
                if guided is None:
                    return median, "AUTO"
                mismatch = max(abs(guided/median-1))
                if mismatch > .12:
                    return median, "AUTO_OVERRIDE"
                # Prefer recent, consistent observations as they accumulate.
                weight = min(1., max(len(self.history)/24, mismatch/.12))
                return guided + weight*(median-guided), "GUIDED"
        return (guided, "GUIDED") if guided is not None else (None, "LEARNING")

    def refine(self, msg, side, obs, confidence, field, fallback, basis=None):
        stamp = msg["sample_mono_us"]
        pose = msg["pose"] if msg["valid"] and len(msg["pose"]) == 33 else []
        info = {"fit": "RAW" if obs.body is not None else "HOLD"}
        # Rejected stereo must not re-enter as a length measurement, as
        # a projected occluder or as an anchor for the two-sphere solver.
        if not pose or obs.depth_reason == "DEPTH_FOLD":
            return obs, stamp, info
        i = int(side == "right")
        pts = [pose[k+i] for k in (11, 13, 15)]
        visible = [all(confidence <= p.get(k, 0.) <= 1 for k in ("presence", "visibility")) for p in pts]
        if not visible[0]:
            return obs, stamp, info
        if obs.body is None:
            for j in (1, 2):
                if pts[j].get(field) is None and pts[j].get("model_m") is None:
                    visible[j] = False
        if fallback and field == "camera_m" and all(visible):
            blocked = self.occlusions(msg, pts, basis, stamp)
            if blocked:
                info["occluded"] = blocked
                if "wrist" in blocked and obs.wrist_source != "hand_depth":
                    visible[2] = False
                if "elbow" in blocked:
                    visible[1] = False
        if not visible[2]:
            body = self.partial(pts, visible, field, basis, stamp, info) if fallback else None
            if body is None:
                info["fit"] = "HOLD"
                return obs._replace(body=None), stamp, info
            return obs._replace(body=body, source="PREDICTED", wrist_source="predicted"), self.stamp, info
        size = np.array([msg["image_width"], msg["image_height"]])
        screen = projection(pts, pose, size[0]/size[1]) if visible[1] else np.zeros(2)
        optical = chain(pts, "camera_m") if field == "camera_m" else None
        lengths, mode = self.lengths(msg, side, pts, all(visible), optical, screen, stamp)
        info.update(calibration=mode, projection_weight=screen.tolist())
        if lengths is None:
            return obs, stamp, info
        info["lengths_m"] = lengths.tolist()
        if field == "camera_m" and fallback and all(visible):
            anchored = self.hand_anchor(obs, pts, lengths, basis, stamp, info)
            if anchored is not None:
                return anchored, stamp, info

        # Keep reliable observations exactly as fused, including palm-root
        # correction and the motion filter's original scale. A short 2-D
        # segment can still have a reliable direction in stereo.
        missing = not visible[1] or obs.body is None
        if "elbow" in info.get("occluded", []):
            # Reliable endpoints can still constrain a geometric rebuild.
            missing = obs.body is None
            screen[:] = 0.
        if field != "camera_m" or not fallback:
            return obs, stamp, info
        if not missing:
            if min(screen) > .55 or obs.wrist_source == "hand_depth":
                return obs, stamp, info
            if optical is not None:
                sizes = np.linalg.norm(np.diff(optical, axis=0), axis=1)
                collapsed = np.any((screen < .55) & (sizes < .60*lengths))
                if "occluded" in info:
                    collapsed = True
                if not collapsed and obs.source != "MODEL":
                    return obs, stamp, info
                if not collapsed and pts[1].get("depth_quality", 1.) >= .18:
                    return obs, stamp, info
        ends = [pts[0], pts[2]]
        anchors = chain(ends, "camera_m")
        if anchors is None or not all(.40 <= p.get("depth_quality", 1.) <= 1. for p in ends):
            return obs, stamp, info
        prior = self.predict(stamp)
        if prior is not None and basis is not None:
            prior = prior @ basis.T  # torso-relative history to optical axes for projection
        if missing and (prior is None or len(self.motion.window) < 3):
            return obs, stamp, info
        model = chain(pts, "model_m") if not missing else None
        model_hint = None
        if model is not None:
            u = model[1]-model[0]
            if np.linalg.norm(u) > .07:
                model_hint = u*lengths[0]/np.linalg.norm(u)
        wrist = anchors[1]-anchors[0]
        reach = np.linalg.norm(wrist)/sum(lengths)
        # At extension the angle inferred from distance has unbounded
        # sensitivity to length error. Prefer the observed pose or hold.
        if reach > .93 or reach < .20:
            return obs, stamp, info
        if reach > .82:
            # Even a biased calibration should not bend a straight arm if
            # the independent model or recent motion supports extension.
            reference = obs.body if obs.body is not None else prior
            u, v = reference[1], reference[0]-reference[1]
            if u @ v > .90*np.linalg.norm(u)*np.linalg.norm(v):
                return obs, stamp, info
        k = msg.get("intrinsics")
        image = None
        if k:
            params = vector([k[key] for key in ("fx", "fy", "cx", "cy")], 4)
            if min(params[:2]) <= 0:
                k = None
            elif not missing:
                image = (anchors[0], vector([pts[1]["x"], pts[1]["y"]], 2), k, size)
        solved = fit_elbow(lengths, wrist, None if prior is None else prior[1],
                           model_hint, None, 0. if missing else float(min(screen)), image)
        if solved is None:
            return obs, stamp, info
        if prior is not None and np.linalg.norm(solved[0]-prior[0]) > .14:
            return obs, stamp, info
        if not missing:
            # A corrupted endpoint must not turn a small correction into a
            # large change of direction, especially at a depth discontinuity.
            if np.max(np.linalg.norm(solved-obs.body, axis=1)) > .18:
                return obs, stamp, info
        info["fit"] = "PREDICTED" if missing else "REBUILT"
        sample = self.stamp if missing else stamp
        if missing:
            info["prediction_ms"] = (stamp-sample)//1000
            info["predicted"] = ["elbow"]
        if k:
            info["elbow_uv"] = project(anchors[0]+solved[1], k, size).tolist()
        return obs._replace(body=solved, source="PREDICTED" if missing else obs.source), sample, info
