"""Refine a front hand in place of guessing identity from handedness labels."""
import numpy as np

PALM = (0, 5, 9, 13, 17)


def candidate(rig, ka, kb, size, front, side):
    # MediaPipe hand points have no per-point visibility. Require agreement
    # in both images and independent depth support instead.
    a, b = [np.array([[p["x"], p["y"]] for p in points])*size for points in (front, side)]
    if not all(np.all((0 <= p) & (p < size)) for p in (a, b)):
        return None
    xyz = rig.triangulate(ka, kb, a, b)
    other = (xyz-rig.t) @ rig.R
    for points, k, uv in ((xyz, ka, a), (other, kb, b)):
        if not np.all((.15 < points[:, 2]) & (points[:, 2] < 5.) & np.isfinite(points).all(axis=1)):
            return None
        error = np.linalg.norm((points @ k.T)[:, :2]/points[:, 2:]-uv, axis=1)
        if error.max() > 5.:
            return None
    x, y = xyz[0], xyz[0]-rig.t
    if abs(x @ y) > .98*np.linalg.norm(x)*np.linalg.norm(y):
        return None
    span = np.linalg.norm(xyz[1:]-x, axis=1)
    width = np.linalg.norm(xyz[1]-xyz[-1])
    if not (.035 < width < .125 and span.min() > .03 and span.max() < .145):
        return None
    # Reject swaps and a single bad knuckle that would tilt the palm.
    if np.max(np.linalg.norm(np.diff(xyz[1:], axis=0), axis=1)) > .045:
        return None
    votes = np.zeros(len(xyz))
    for points, view in ((front, xyz), (side, other)):
        for i, p in enumerate(points):
            if p.get("camera_m") is None or p.get("depth_quality", 0.) < .4:
                continue
            difference = np.linalg.norm(view[i]-p["camera_m"])
            if difference < .035:
                votes[i] += p["depth_quality"]
            elif difference > .065 and p["depth_quality"] >= .7:
                return None
    if not votes[0] or np.count_nonzero(votes) < 4:
        return None
    return xyz, votes


def fuse_palms(rig, ka, kb, size, hands, side_palms):
    matches = []
    for i, hand in enumerate(hands):
        front = [hand["landmarks"][k] for k in PALM]
        for j, other in enumerate(side_palms):
            pair = candidate(rig, ka, kb, size, front, other)
            if pair is not None:
                matches.append((i, j, pair))
    result, fused = list(hands), []
    for i, j, (xyz, votes) in matches:
        if sum(a == i or b == j for a, b, _ in matches) != 1:
            continue
        points = list(hands[i]["landmarks"])
        for k, x, support in zip(PALM, xyz, votes):
            points[k] = dict(points[k], camera_m=x.tolist(), depth_quality=min(.95, .5+.25*support),
                             multiview=True)
        result[i] = dict(hands[i], landmarks=points)
        fused.append(i)
    return result, fused
