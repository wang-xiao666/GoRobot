"""Human arm constraints in shoulder-relative optical axes, before robot IK."""
from collections import deque

import numpy as np

from .fusion import chain, projection, quality
from .kinematics import vector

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
    d = np.clip(d, np.sqrt(a*a+b*b+2*a*b*np.cos(np.radians(160))), a+b)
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
    def __init__(self):
        self.history = deque(maxlen=35)
        self.body = None
        self.velocity = np.zeros((2, 3))
        self.stamp = self.learned = 0

    def accept(self, body, stamp):
        # Called only after the motion outlier gate accepts a real sample.
        dt = (stamp-self.stamp)*1e-6
        if self.body is not None and 0 < dt < .2:
            v = (body-self.body)/dt
            v /= np.maximum(1., np.linalg.norm(v, axis=1)[:, None]/1.5)
            self.velocity = .65*self.velocity + .35*v
        else:
            self.velocity.fill(0.)
        self.stamp, self.body = stamp, body.copy()

    def predict(self, stamp):
        age = (stamp-self.stamp)*1e-6
        if self.body is None or not 0 < age < .15:
            return None
        t = np.clip(age-.08, 0., .07)
        return self.body + self.velocity*(min(.08, age)+t-t*t/.14)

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
        if not pose:
            return obs, stamp, info
        i = int(side == "right")
        pts = [pose[k+i] for k in (11, 13, 15)]
        visible = [all(confidence <= p.get(k, 0.) <= 1 for k in ("presence", "visibility")) for p in pts]
        if not visible[0] or not visible[2]:
            return obs, stamp, info
        size = np.array([msg["image_width"], msg["image_height"]])
        screen = projection(pts, pose, size[0]/size[1]) if visible[1] else np.zeros(2)
        optical = chain(pts, "camera_m") if field == "camera_m" else None
        lengths, mode = self.lengths(msg, side, pts, all(visible), optical, screen, stamp)
        info.update(calibration=mode, projection_weight=screen.tolist())
        if lengths is None:
            return obs, stamp, info
        info["lengths_m"] = lengths.tolist()

        # Keep reliable observations exactly as fused, including palm-root
        # correction and the motion filter's original scale. A short 2-D
        # segment can still have a reliable direction in stereo.
        missing = not visible[1] or obs.body is None
        if field != "camera_m" or not fallback:
            return obs, stamp, info
        if not missing:
            if min(screen) > .55 or obs.wrist_source == "hand_depth":
                return obs, stamp, info
            if optical is not None:
                sizes = np.linalg.norm(np.diff(optical, axis=0), axis=1)
                collapsed = np.any((screen < .55) & (sizes < .60*lengths))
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
        if missing and prior is None:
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
        if k:
            info["elbow_uv"] = project(anchors[0]+solved[1], k, size).tolist()
        return obs._replace(body=solved, source="PREDICTED" if missing else obs.source), sample, info
