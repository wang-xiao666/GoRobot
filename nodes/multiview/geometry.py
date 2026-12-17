"""Calibrate rectified left optical frames. Points in metres, pixels in full resolution."""
from dataclasses import dataclass
import os
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import yaml

from . import charuco

MIN_TRAIN = 12
HOLDOUT = 3


def matrix(k):
    return np.array([[k["fx"], 0., k["cx"]], [0., k["fy"], k["cy"]], [0., 0., 1.]])


def board(length):
    return np.float32([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])*(length/2)


@dataclass
class Rig:
    # p_front = R @ p_side + t
    R: np.ndarray
    t: np.ndarray

    def __post_init__(self):
        if (self.R.shape != (3, 3) or self.t.shape != (3,)
                or not np.allclose(self.R.T @ self.R, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(self.R), 1.)
                or not .1 < np.linalg.norm(self.t) < 5.):
            raise ValueError("外参无效或相机间距异常")

    def projections(self, ka, kb):
        return ka @ np.eye(3, 4), kb @ np.column_stack((self.R.T, -self.R.T @ self.t))

    def triangulate(self, ka, kb, a, b):
        pa, pb = self.projections(ka, kb)
        h = cv2.triangulatePoints(pa, pb, np.asarray(a, float).T, np.asarray(b, float).T)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (h[:3]/h[3]).T

    def validate(self, ka, kb, pairs, length, *, is_charuco=False):
        errors, pixels = [], []
        for pair in pairs:
            if is_charuco:
                mask = charuco.common(pair)
                if not charuco.enough(mask):
                    raise ValueError("复核样本共同角点不足")
                a, b = np.asarray(pair)[:, mask]
                grid = charuco.GRID[mask]*length
            else:
                a, b = pair
            xyz = self.triangulate(ka, kb, a, b)
            if not np.isfinite(xyz).all():
                raise ValueError("三角测量失败")
            if is_charuco:
                # Inner corners span only three squares. Check long baselines
                # across the board, excluding the less informative short edges.
                i, j = np.triu_indices(len(grid), 1)
                expected = np.linalg.norm(grid[i]-grid[j], axis=1)
                measured = np.linalg.norm(xyz[i]-xyz[j], axis=1)
                errors.extend(abs(measured-expected)[expected >= .39*length]*1000)
            else:
                edges = np.linalg.norm(xyz-np.roll(xyz, 1, axis=0), axis=1)
                errors.extend(abs(edges-length)*1000)
            for p, uv in zip(self.projections(ka, kb), (a, b)):
                q = xyz @ p[:, :3].T + p[:, 3]
                if np.any(q[:, 2] <= .1):
                    raise ValueError("验证点在相机后方")
                pixels.extend(np.linalg.norm(q[:, :2]/q[:, 2:]-uv, axis=1))
        return dict(edge_p95_mm=float(np.percentile(errors, 95)),
                    reproj_p95_px=float(np.percentile(pixels, 95)))


def view_geometry(pairs, is_charuco):
    """Board centres and apparent sizes in each camera, independent of visible IDs."""
    if is_charuco:
        footprints = np.array([charuco.footprint(pair) for pair in pairs])
        return footprints[:, :, 2], np.linalg.norm(footprints[:, :, :2], axis=(2, 3))
    views = np.asarray(pairs)
    return views.mean(axis=2), np.linalg.norm(views[:, :, 0]-views[:, :, 2], axis=2)


def coverage(centers, scales, size):
    # Each axis must pass in BOTH cameras. 1.0 means the minimum was met.
    xy = np.ptp(centers, axis=0) / (np.array(size)*.12)
    depth = (scales.max(axis=0)/np.maximum(scales.min(axis=0), 1.e-6)-1.)/.18
    return np.column_stack((xy, depth))


def solve(pairs, ka, kb, size, length, *, is_charuco=False):
    if len(pairs) < MIN_TRAIN+HOLDOUT:
        raise ValueError("至少需要 15 组样本")
    train, test = pairs[:-HOLDOUT], pairs[-HOLDOUT:]
    centers, scales = view_geometry(train, is_charuco)
    if is_charuco:
        masks = [charuco.common(pair) for pair in train]
        objects = [charuco.GRID[mask]*length for mask in masks]
        views = [np.float32(pair)[:, mask] for pair, mask in zip(train, masks)]
    else:
        views = np.float32(train)
        objects = [board(length)]*len(train)
    indices = list(range(len(train)))
    while True:
        score = coverage(centers[indices], scales[indices], size)
        if np.any(score < 1.):
            missing = [f"{'AB'[i]} {('左右', '上下', '远近')[j]} {int(score[i, j]*100)}%"
                       for i, j in np.argwhere(score < 1.)]
            raise ValueError(f"采样范围不足（训练集 {len(indices)} 组，留出 {HOLDOUT} 组），"
                             + "、".join(missing) + "。补足后再采 3 个新位置用于验证")
        a, b = [[np.ascontiguousarray(views[i][j]) for i in indices] for j in (0, 1)]
        result = cv2.stereoCalibrateExtended(
            [objects[i] for i in indices], b, a, kb.copy(), np.zeros(5), ka.copy(), np.zeros(5),
            size, None, None, flags=cv2.CALIB_FIX_INTRINSIC,
            criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 80, 1e-8))
        rms, rotation, translation = result[0], result[5], result[6]
        per_view = np.max(result[-1], axis=1)
        if max(per_view) <= max(1.5, 2.5*np.median(per_view)):
            break
        if len(indices) <= MIN_TRAIN:
            raise ValueError("异常样本过多，请增加稳定样本")
        indices.pop(int(np.argmax(per_view)))
    rig = Rig(rotation, translation.ravel())
    metrics = rig.validate(ka, kb, test, length, is_charuco=is_charuco)
    metrics.update(rms_px=float(rms), used=len(indices), rejected=len(train)-len(indices))
    if not (rms <= 1. and metrics["edge_p95_mm"] <= 10 and metrics["reproj_p95_px"] <= 1.5):
        raise ValueError(f"标定质量未通过，请重新采集: {metrics}")
    return rig, metrics


def save(cfg, rig, size, length, metrics, ka, kb, *, is_charuco=False):
    target = cfg["extrinsics"]
    target.parent.mkdir(parents=True, exist_ok=True)
    data = dict(version=1, frame="rectified_left_side_to_front", front_serial=cfg["front_serial"],
                side_serial=cfg["side_serial"], size=list(size), metrics=metrics,
                R=rig.R.tolist(), t_m=rig.t.tolist(), front_K=ka.tolist(), side_K=kb.tolist())
    if is_charuco:
        data.update(target=charuco.NAME, board_m=length, square_m=length/5, marker_m=length*11/75)
    else:
        data.update(target="apriltag_36h11_0", tag_m=length)
    with NamedTemporaryFile("w", dir=target.parent, delete=False) as f:
        yaml.safe_dump(data, f, sort_keys=False)
    os.replace(f.name, target)


def load(cfg, size, ka, kb):
    path = cfg["extrinsics"]
    if not path.exists():
        raise ValueError("未找到双相机外参，先运行 ./scripts/dual_zed.sh calibrate")
    data = yaml.safe_load(path.read_text())
    if data["version"] != 1 or data["frame"] != "rectified_left_side_to_front":
        raise ValueError("标定版本或坐标方向不符")
    check_cameras(data, cfg, size, ka, kb)
    return Rig(np.array(data["R"], float), np.array(data["t_m"], float)), data


def check_cameras(data, cfg, size, ka, kb):
    if (any(data[k] != cfg[k] for k in ("front_serial", "side_serial"))
            or not np.array_equal(data["size"], size)):
        raise ValueError("相机序列号、方向或分辨率与标定不符")
    for k, key in ((ka, "front_K"), (kb, "side_K")):
        if k is not None and not np.allclose(k, data[key], atol=3., rtol=.002):
            raise ValueError("相机内参发生变化，请重新标定")
