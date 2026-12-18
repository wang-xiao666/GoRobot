"""Fit phase-conditioned motion primitives to real RGB demonstrations only."""

import argparse
import hashlib
import json
import zipfile
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from .rig import BASE

# Hand annotations in NIST IROS 2017 Task 1, seconds. Each tuple denotes
# pickup, start of final alignment, end of seating. No simulation labels.
REACHES = {
    "shaft": [
        (18.15, 19.14, 20.43),
        (21.92, 22.82, 23.2),
        (26.21, 27.16, 28.18),
        (29.31, 30.24, 31.15),
        (32.19, 32.95, 33.68),
        (34.64, 35.59, 36.34),
        (70.02, 70.55, 71.29),
        (72.13, 72.92, 73.68),
        (74.73, 75.52, 76.65),
    ],
    "thread": [
        (37.68, 38.36, 39.0),
        (44.45, 45.76, 46.3),
        (49.4, 50.14, 50.6),
        (55.2, 55.97, 56.45),
        (61.17, 62.19, 62.65),
    ],
}
# Peaks, troughs and next peaks of the fingertips in the four nut ROIs.
TURNS = [
    (38.3, 760, 226, [80, 89, 93, 100, 104, 111, 117, 121, 128, 131, 138]),
    (51.0, 1150, 304, [29, 38, 42, 48, 51, 57, 61, 67, 70, 76, 80]),
    (56.4, 710, 514, [23, 33, 37, 45, 49, 55, 59, 64, 69, 75, 80]),
    (62.2, 1082, 420, [43, 51, 55, 61, 65, 70, 74, 79, 82]),
]
MODEL = BASE / "bimanual/human.npz"
NIST = "d95db91c4c839e4e6588a62c1355dd748a213ba1bcdb2b4dec6f7a8d147e44df"
LABELS = "0624c16ffe733ad57cea43620545801bba91881ec1e6a10b4118aee37c6ce0e0"


def check(p, digest):
    if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected demonstration source {p}")


def motion(frames):
    """Cumulative image motion in a hand ROI as a fraction of total travel."""
    a = np.array(frames, dtype=np.int16)
    dist = np.abs(np.diff(a, axis=0))
    weights = np.maximum(dist - 8, 0).mean(axis=(1, 2))
    if weights.sum() < 0.01:
        raise ValueError("No motion")
    return np.r_[0.0, np.cumsum(weights) / weights.sum()]


def nist(path):
    check(path, NIST)
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)

    def clip(t, n):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        for _ in range(n):
            ok, img = cap.read()
            if not ok:
                raise ValueError("truncated clip")
            yield img

    for task, intervals in REACHES.items():
        for a, b, c in intervals:
            images = [
                cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (320, 180), interpolation=cv2.INTER_AREA)
                for f in clip(a, round((c - a) * fps) + 1)
            ]
            k = round((b - a) * fps)
            yield task, motion(images[: k + 1])
            if task == "shaft":
                yield "seat", motion(images[k:])
    for t, x, y, indices in TURNS:
        trajectory = []
        for f in clip(t, indices[-1] + 1):
            roi = f[y - 100 : y + 50, x - 90 : x + 90]
            mask = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb), (44, 145, 0), (252, 255, 130))
            iy, ix = np.where(mask)
            trajectory.append(np.median(ix[iy > iy.max() - 35]))
        for i, (a, b) in enumerate(pairwise(indices)):
            values = np.array(trajectory[a : b + 1])
            if abs(values[-1] - values[0]) < 6:
                raise ValueError("lost fingertip")
            yield (
                ("return" if i % 2 else "drive"),
                np.clip((values - values[0]) / (values[-1] - values[0]), 0, 1),
            )
    cap.release()


def kit(root, take, hashes):
    # Front-view RGB. Subject's right arm is on the left of the image.
    name = f"take_{take}"
    with zipfile.ZipFile(root / "kit_gt.zip") as z:
        labels = json.loads(
            z.read(f"bimacs_rgbd_data_ground_truth/subject_1/task_6_w_hard_drive/{name}.json")
        )
    starts = {}
    for s, code in [("right", 3), ("left", 5)]:
        seq = labels[s + "_hand"]
        starts[s] = next(t for t, k in zip(seq[::2], seq[1::2]) if k == code)
    end = max(starts.values())
    frames = []
    for i in range(end + 1):
        rgb = (root / name / f"{i}.png").read_bytes()
        hashes.add(hashlib.sha256(rgb).hexdigest())
        frames.append(cv2.imdecode(np.frombuffer(rgb, np.uint8), 0)[135:350, 120:520])
    frames = np.stack(frames)
    for i, s in enumerate(["left", "right"]):
        yield s, motion(frames[:, :, 185:] if not i else frames[:, :, :185])


def basis(t):
    a = np.exp(-0.5 * ((np.asarray(t)[..., None] - np.linspace(0, 1, 12)) / 0.095) ** 2)
    return a / a.sum(axis=-1, keepdims=True)


def fit(curves):
    t = np.linspace(0.0, 1.0, 101)
    y = np.stack([np.interp(t, np.linspace(0, 1, len(c)), c) for c in curves])
    x = basis(t)
    coef = np.linalg.solve(x.T @ x + 0.01 * np.eye(x.shape[1]), x.T @ y.mean(0))
    return coef


def predict(weights, t):
    y = basis(t) @ weights
    lo, hi = basis([0, 1]) @ weights
    return np.clip((y - lo) / (hi - lo), 0, 1)


def load(model=MODEL):
    with np.load(model) as p:
        return {k: predict(p[k], np.linspace(0.0, 1.0, 1001)) for k in p.files}


def train(root):
    check(root / "kit_gt.zip", LABELS)
    train_hashes = set()
    samples = {}
    for key, y in nist(root / "nist17.mp4"):
        samples.setdefault(key, []).append(y)
    for take in range(8):
        for key, y in kit(root, take, train_hashes):
            samples.setdefault(key, []).append(y)
    coeff = {k: fit(ys) for k, ys in samples.items()}
    np.savez(MODEL, **coeff)
    report = {
        "nist17": NIST,
        "kit_label_sha": LABELS,
        "kit_train": list(range(8)),
        "kit_unseen": [8, 9],
        "kit_train_frames": sorted(train_hashes),
        "curve_counts": {k: len(y) for k, y in samples.items()},
    }
    other = set()
    errors = []
    for take in [8, 9]:
        for k, y in kit(root, take, other):
            errors.append(abs(y - predict(coeff[k], np.linspace(0, 1, len(y)))).mean())
    if other & train_hashes:
        raise ValueError("KIT leakage")
    report.update(kit_test_frames=sorted(other), kit_reach_mae=np.mean(errors))
    MODEL.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(report["curve_counts"], report["kit_reach_mae"])
    for k, y in load().items():
        print(k, y[::100].round(2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    train(p.parse_args().root)
