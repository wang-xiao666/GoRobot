"""Temporal fiducial tracking followed by supervised action chunk regression."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from .data import digest, manifest, prefix
from .scenes import CENTER, FIELD, OBS, SIDE, TASKS, direction

cv2.setNumThreads(1)


def bands(mask):
    """Return two centres (upper first) and projected diameter in millimetres."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) < 2:
        raise ValueError("Missing marker")
    pair = sorted(contours, key=cv2.contourArea, reverse=True)[:2]
    centers = []
    for contour in pair:
        m = cv2.moments(contour)
        area = m["m00"]
        if area < 400:
            raise ValueError("Occluded marker")
        centers.append([m["m10"] / area, m["m01"] / area])

    c = np.array(sorted(centers, key=lambda p: p[1]))
    dc = c[0] - c[1]
    if dc[1] > -50:
        raise ValueError("Ambiguous marker")
    widths = []
    # The extreme edges of both index rings are tangent to the same cylinder.
    # Refine the transverse component without using the area of the visible face.
    pair.sort(key=lambda p: p[:, 0, 1].mean())
    for _ in range(2):
        tangent = np.array([dc[1], -dc[0]]) / np.linalg.norm(dc)
        widths = []
        for i, contour in enumerate(pair):
            projection = contour[:, 0] @ tangent
            hi, lo = projection.max(), projection.min()
            c[i] += tangent * ((hi + lo) / 2 - c[i] @ tangent)
            widths.append(hi - lo + 1.0)
        dc = c[0] - c[1]
    width = np.mean(widths)
    c = (c + 0.5 - SIDE / 2) * np.array([1.0, -1.0]) * FIELD / SIDE + [0.0, CENTER]
    return c, width * FIELD / SIDE


def track(mask):
    # Two orthographic views along -Y and +X (from object to camera).
    measurements = [bands(view) for view in np.hsplit(mask, 2)]
    centers, widths = zip(*measurements)
    delta = np.diff(centers, axis=1)[:, 0]
    slope = delta[:, 0] / delta[:, 1]
    axis = direction(slope)
    width = np.mean(widths)
    # Visible half of a cylinder: mean front depth of a projected semicircle is pi*r/4.
    correction = np.pi / 8 * width * np.array([-axis[1], axis[0]])
    mid = np.mean(centers, axis=1) - correction[:, None] * delta / np.linalg.norm(delta, axis=1)[:, None]
    return np.r_[mid[:, 0], mid[:, 1].mean(), axis, width]


def features(frames):
    if len(frames) != OBS:
        raise ValueError("Incomplete observation window")
    tools, fixtures = [], []
    for frame in frames:
        tools.append(track(cv2.inRange(frame, (0, 120, 132), (99, 255, 255))))
        fixtures.append(track(cv2.inRange(frame, (145, 70, 0), (255, 210, 92))))
    # Fit constant velocity to the scanning motion, estimate pose at handoff.
    t = np.arange(OBS) - (OBS - 1) / 2
    tool = np.mean(tools, axis=0)
    tool[:3] += t[-1] * (t @ np.asarray(tools)[:, :3]) / (t @ t)
    fixture = np.mean(fixtures, axis=0)
    a, b = tool[3:6], fixture[3:6]
    w = tool[-1]
    return np.r_[fixture[:3] - tool[:3], a, b, a[:2] / a[2], b[:2] / b[2], w, b * w, b * w * w, 1.0]


def fit(x, y):
    """Learn the full time series, including feed and spindle motion, from demonstrations."""
    mu, scale = x.mean(axis=0), x.std(axis=0)
    mu[-1], scale[-1] = 0, 1
    z = (x - mu) / scale
    coef = np.linalg.solve(z.T @ z + np.eye(z.shape[1]) * 0.001, z.T @ y.reshape(len(y), -1))
    return mu, scale, coef


def predict(model, task, frames):
    x = features(frames)
    i = TASKS.index(task)
    return (((x - model["mu"][i]) / model["scale"][i]) @ model["coef"][i]).reshape(-1, 6)


def example(folder, row):
    path = folder / (row["id"] + ".mp4")
    label = path.with_suffix(".npy")
    if digest(path) != row["sha256"] or digest(label) != row["actions_sha256"]:
        raise ValueError(f"Modified training example {path}")
    return features(prefix(path)), np.load(label)


def train(root):
    folder = root / "train"
    rows = manifest(root, "train")
    models = []
    for task in TASKS:
        pairs = [example(folder, r) for r in rows if r["task"] == task]
        models.append(fit(*map(np.asarray, zip(*pairs))))
        print(task, len(pairs), flush=True)
    mu, scale, coef = map(np.stack, zip(*models))
    np.savez(
        root / "policy.npz",
        mu=mu,
        scale=scale,
        coef=coef,
        training_manifest=digest(folder / "manifest.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    train(p.parse_args().root)
