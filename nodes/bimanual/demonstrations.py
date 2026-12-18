"""Supervised imitation from RGB. No simulator state or generated trajectory labels."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .extra import directory, regions
from .learn import LABELS, NIST, REACHES, TURNS, check, fit, kit, nist

ROOT = Path("build/human")
WEIGHTS = Path("models/bimanual/video.npz")
# Manually identified pickup and arrival times and fixture landmarks in the
# 1280 x 720 NIST 2017 recording. Targets are independent of the tracked hand.
TRANSPORT = [
    (18.15, 19.14, 820, 402),
    (29.31, 30.24, 952, 254),
    (32.19, 32.95, 960, 322),
    (34.64, 35.59, 948, 214),
    (70.02, 70.55, 828, 500),
    (72.13, 72.92, 1090, 294),
    (74.73, 75.52, 1164, 204),
    (37.68, 38.36, 805, 218),
    (55.2, 55.97, 732, 502),
    (61.17, 62.19, 1106, 386),
]


def clip(cap, start, n):
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    for _ in range(n):
        ok, frame = cap.read()
        if not ok:
            raise ValueError("Incomplete demonstration")
        yield frame


def feature(frames):
    """Temporal distances on equal-length grayscale clips, no path/label/metadata."""
    gray = np.stack(
        [
            cv2.resize(
                cv2.cvtColor(f, cv2.COLOR_BGR2GRAY),
                (160, 96),
                interpolation=cv2.INTER_AREA,
            )
            for f in frames
        ]
    ).astype(np.float32)
    if len(gray) != 60:
        raise ValueError("Expected 60 frames")
    x = gray.reshape(60, -1)
    x -= x.mean(axis=0, keepdims=True)
    cov = x @ x.T
    total = np.trace(cov)
    if total < 1000:
        raise ValueError("No motion in demonstration")
    delta = np.maximum(0, np.diag(cov)[:, None] + np.diag(cov) - 2 * cov)
    # Travel of motion centroids, footprint, and temporal recurrence. Avoid
    # color, camera position, frame count and appearance shortcuts.
    motion = np.maximum(np.abs(gray[2:] - gray[:-2]) - 12, 0)
    mass = motion.sum(axis=(1, 2))
    if mass.sum() < 10:
        raise ValueError("Insufficient motion")
    valid = mass > np.percentile(mass, 25)
    if not np.any(valid):
        raise ValueError("Insufficient temporal variation")
    xy = np.column_stack(
        (
            motion.sum(axis=1) @ np.arange(160) / 160,
            motion.sum(axis=2) @ np.arange(96) / 96,
        )
    )
    xy = xy[valid] / mass[valid, None]
    spread = np.linalg.norm(np.std(xy, axis=0))
    extent = (np.ptp(gray, axis=0) > 40).mean()
    return np.array(
        [
            np.log1p(10 * spread),
            np.log1p(15 * extent),
            np.mean(np.diag(delta, 3)) * 10 / total,
            np.mean(np.diag(delta, 30)) * 10 / total,
        ],
        dtype=float,
    )


def classifier(x, labels):
    # Class-balanced logistic regression with a free intercept.
    z = np.column_stack([x, np.ones(len(x))])
    y = np.asarray(labels)
    w = np.array([1.0 / np.count_nonzero(y == v) for v in y])
    beta = np.zeros(z.shape[1])
    reg = np.diag([0.003] * x.shape[1] + [0])
    for _ in range(15):
        error = 1 / (1 + np.exp(y * (z @ beta)))
        grad = reg @ beta - z.T @ (w * y * error)
        hess = reg + z.T @ ((w * error * (1 - error))[:, None] * z)
        beta -= np.linalg.solve(hess, grad)
    return beta


def skin(img):
    return cv2.inRange(
        cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb), (44, 145, 0), (252, 255, 130)
    )


def track(img):
    m = skin(img)
    # Restrict the mask to the white task board.
    m[:, :95] = 0
    m[:, 1240:] = 0
    m[:40] = 0
    m[610:] = 0
    m[360:, :120] = 0
    m[:150, :380] = 0
    m[450:, 900:1000] = 0
    cnt = max(
        cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
        key=cv2.contourArea,
    )
    y, x = np.where(cv2.drawContours(m * 0, [cnt], 0, 255, -1))
    return [np.median(x[y > y.max() - 45]), np.max(y) - 28]


def motion_field(cap):
    """Regress 2D hand displacements over short horizons against hand-to-fixture error."""
    errors, actions = [], []
    for a, b, x, y in TRANSPORT:
        points = np.array(
            [track(f) for f in clip(cap, a, 1 + round((b - a) * cap.get(5)))]
        )
        # Temporal resampling with equal weight per example.
        p = np.stack(
            [
                np.interp(
                    np.linspace(0, len(points) - 1, 13), np.arange(len(points)), v
                )
                for v in points.T
            ],
            axis=1,
        )
        errors.extend([x, y] - p[:-2])
        actions.extend(p[2:] - p[:-2])
    e, u = np.array(errors), np.array(actions)
    return e, u


def stroke(cap):
    # Signed lower finger travel in units of apparent half hand width.
    # This is an angular proxy, not a measurement of joint angle or torque.
    spans = []
    for t, x, y, peaks in TURNS:
        pos = []
        widths = []
        for f in clip(cap, t, peaks[-1] + 1):
            v, u = np.where(skin(f[y - 100 : y + 50, x - 90 : x + 90]))
            band = u[v > v.max() - 35]
            pos.append(np.median(band))
            widths.append(np.percentile(band, 95) - np.percentile(band, 5))
        dx = -np.diff(np.array(pos)[peaks])[::2]
        spans.extend(2 * np.arctan(dx / np.median(widths)))
    return np.asarray(spans)


def kit_frames(root, subject, take, start, hashes=None):
    for i in range(start, start + 60):
        data = (directory(subject, take, root) / f"{i}.png").read_bytes()
        if hashes is not None:
            hashes.add(hashlib.sha256(data).hexdigest())
        yield cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def training_clips(cap, root, hashes):
    for a, _, _ in REACHES["shaft"]:
        yield feature(clip(cap, a - 0.25, 60)), -1
    for t in [39.7, 45.85, 51.5, 57.3, 62.8]:
        yield feature(clip(cap, t, 60)), 1
    for take in range(8):
        for first in regions(1, take, root):
            yield feature(kit_frames(root, 1, take, first, hashes)), 1


def train(root=ROOT):
    check(root / "nist17.mp4", NIST)
    check(root / "kit_gt.zip", LABELS)
    cap = cv2.VideoCapture(str(root / "nist17.mp4"))
    hashes = set()
    x, y = map(np.array, zip(*training_clips(cap, root, hashes)))
    cls = classifier(x, y)
    e, u = motion_field(cap)
    field = np.linalg.lstsq(e, u, rcond=None)[0]
    spans = stroke(cap)
    cap.release()
    samples = {}
    for k, v in nist(root / "nist17.mp4"):
        samples.setdefault(k, []).append(v)
    for i in range(8):
        for k, v in kit(root, i, hashes):
            samples.setdefault(k, []).append(v)
    weights = {k: fit(vals) for k, vals in samples.items()}
    weights.update(field=field, selector=cls, swing=np.median(spans))
    WEIGHTS.parent.mkdir(exist_ok=True, parents=True)
    np.savez(WEIGHTS, **weights)
    loo = []
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        loo.append(np.r_[x[i], 1] @ classifier(x[keep], y[keep]))
    report = {
        "nist17": NIST,
        "kit_label_sha": LABELS,
        "kit_train_frames": sorted(hashes),
        "kit_train": list(range(8)),
        "transport": TRANSPORT,
        "field": field.tolist(),
        "strokes": spans.tolist(),
        "median_swing": float(weights["swing"]),
        "selection_loo_scores": loo,
        "selection_labels": y.tolist(),
        "weights_sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
    }
    WEIGHTS.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print("selection LOO", np.sign(loo) @ y, np.round(loo, 2), y)
    print("spatial field", field, "swing", weights["swing"])
    print("spatial residual", np.linalg.matrix_power(np.eye(2) - field, 30))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=ROOT)
    from .recurrence import train as train_readiness

    root = parser.parse_args().root
    train(root)
    train_readiness(root)
