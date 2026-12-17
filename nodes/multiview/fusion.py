"""Single-operator upper body observations in the front left optical frame."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import sys

import numpy as np

from .geometry import load, matrix
from .palms import fuse_palms
from .stream import paired, settings

JOINTS = (11, 12, 13, 14, 15, 16, 23, 24)


def visible(p):
    return (min(p.get("visibility", 0), p.get("presence", 0)) >= .55
            and 0 <= p.get("x", -1) < 1 and 0 <= p.get("y", -1) < 1)


def depth(p):
    if not visible(p) or p.get("depth_quality", 0) < .40 or p.get("camera_m") is None:
        return None
    xyz = np.asarray(p["camera_m"], float)
    if xyz.shape == (3,) and np.isfinite(xyz).all() and .15 < xyz[2] < 5.:
        return xyz


def fuse(rig, ka, kb, size, front, side):
    """Fuse only observations with geometric support. Never translate model_m."""
    if len(front) != 33 or len(side) != 33:
        return front, {}
    common = [i for i in JOINTS if visible(front[i]) and visible(side[i])]
    if len(common) < 2:
        return front, {}
    a, b = [np.array([[pose[i]["x"], pose[i]["y"]] for i in common])*size
            for pose in (front, side)]
    xyz = rig.triangulate(ka, kb, a, b)
    # Reprojection, positive depths and a minimum ray angle reject nearly
    # parallel rays and incorrect assignments at crossed arms.
    accepted = {}
    for idx, x, u, v in zip(common, xyz, a, b):
        if not np.isfinite(x).all() or not .15 < x[2] < 5.:
            continue
        y = rig.R.T @ (x-rig.t)
        if not .15 < y[2] < 5. or abs(x@(x-rig.t)) > .98*np.linalg.norm(x)*np.linalg.norm(x-rig.t):
            continue
        error = max(np.linalg.norm((ka @ x)[:2]/x[2]-u),
                    np.linalg.norm((kb @ y)[:2]/y[2]-v))
        if error > 6.:
            continue
        votes = []
        direct, oblique = depth(front[idx]), depth(side[idx])
        for point, z in ((front[idx], direct),
                         (side[idx], None if oblique is None else rig.R @ oblique + rig.t)):
            if z is None:
                continue
            if np.linalg.norm(z-x) < .045+.025*x[2]:
                votes.append((z, point["depth_quality"]))
        # A bare 2D match does not overrule two inconsistent depth sensors.
        if votes:
            total = sum(q for _, q in votes)
            estimate = (x+sum(q*z for z, q in votes))/(1+total)
            accepted[idx] = estimate, min(.95, .6+.2*total), "MULTI"
        elif error < 2.5 and direct is None and oblique is None:
            accepted[idx] = x, .48, "TRIANGULATED"

    # Require a common torso anchor and corroboration at a second point.
    supported = {i for i, (_, _, origin) in accepted.items() if origin == "MULTI"}
    if not supported.intersection((11, 12, 23, 24)) or len(supported) < 2:
        return front, {}
    for idx in (13, 14, 15, 16):
        p = side[idx]
        pos = depth(p)
        if visible(front[idx]) or pos is None or p["depth_quality"] < .65 or idx-2 not in accepted:
            continue
        x = rig.R @ pos+rig.t
        if .15 < x[2] < 5. and .12 < np.linalg.norm(x-accepted[idx-2][0]) < .5:
            accepted[idx] = x, .6, "SIDE"

    result, sources = list(front), {}
    for i, (x, score, origin) in accepted.items():
        uv = (ka @ x)[:2]/x[2]/size
        if not np.all((0 <= uv) & (uv < 1)):
            continue
        p = dict(front[i], camera_m=x.tolist(), depth_quality=score)
        if origin == "SIDE":
            p.update(x=float(uv[0]), y=float(uv[1]), visibility=side[i]["visibility"],
                     presence=side[i]["presence"], model_m=None)
        result[i] = p
        sources[str(i)] = origin
    return result, sources


@contextmanager
def dual_frames(path, models, variant, side_palms=False):
    from nodes.zed2i.landmarks import Landmarkers
    cfg = settings(path)
    if not cfg["extrinsics"].exists():
        raise ValueError("请先运行 ./scripts/dual_zed.sh calibrate 标定双相机")
    with ExitStack() as stack:
        stream = stack.enter_context(paired(cfg, require_both=False))
        side = stack.enter_context(Landmarkers(variant, pose_only=not side_palms, side_palms=side_palms))
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        print(f"Dual ZED A={cfg['front_serial']} B={cfg['side_serial']}", file=sys.stderr)
        yield detect_pairs(stream, cfg, models, side, pool)


def detect_pairs(stream, cfg, models, side, pool):
    rig, checked_side = None, False
    for a, b in stream:
        size = a.bgr.shape[1::-1]
        if b is not None and b.bgr.shape != a.bgr.shape:
            raise ValueError("双相机图像尺寸不同")
        ka = matrix(a.intrinsics)
        kb = matrix(b.intrinsics) if b is not None else None
        if rig is None or (b is not None and not checked_side):
            rig, _ = load(cfg, size, ka, kb)
            checked_side = b is not None
        task = pool.submit(side.detect, b) if b is not None else None
        pose, hands = models.detect(a)
        meta = dict(front_serial=cfg["front_serial"], side_serial=cfg["side_serial"],
                    front_sensor_us=a.sensor_ns//1000, sources={}, status="FRONT_ONLY")
        if task is not None:
            other, palms = task.result()
            fused, sources = fuse(rig, ka, kb, size, pose, other)
            meta.update(skew_ms=round((b.sensor_ns-a.sensor_ns)/1e6, 3),
                        side_sensor_us=b.sensor_ns//1000, sources=sources,
                        front_points=pose[11:17], side_points=other[11:17])
            if palms and hands:
                hands, matches = fuse_palms(rig, ka, kb, size, hands, palms)
                meta["fused_palms"] = matches
            if sources or meta.get("fused_palms"):
                pose = fused
                meta["status"] = "FUSED"
                # Keep the older real sample time for watchdog expiry.
                a = replace(a, sample_mono_us=min(a.sample_mono_us, b.sample_mono_us))
        yield a, pose, hands, meta
