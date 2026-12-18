"""Optical-flow evidence for a demonstration versus an initial reach."""

import hashlib
import itertools
import json

import cv2
import numpy as np

from .demonstrations import ROOT, WEIGHTS, classifier, clip, kit_frames, regions
from .learn import NIST, REACHES, check

GATE = WEIGHTS.with_name("recurrence.npz")


def recurrence(frames):
    x = [
        cv2.resize(
            cv2.cvtColor(f, cv2.COLOR_BGR2GRAY),
            (160, 120),
            interpolation=cv2.INTER_AREA,
        )
        for f in frames[::3]
    ]
    flows = np.stack(
        [
            cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 13, 3, 5, 1.1, 0)
            for a, b in itertools.pairwise(x)
        ]
    )
    # Suppress optical flow outliers on low texture regions. The KIT
    # frontal camera shows a large downward movement during the initial
    # reach. Turning is locally repetitive with much smaller net travel.
    flows = np.clip(flows, -5, 5)
    dy = flows[:, :, :, 1].sum(axis=0)
    path = np.linalg.norm(flows, axis=-1).sum(axis=0)
    return np.array(
        [
            dy.mean(),
            np.mean(dy > 7) * 10,
            np.mean(dy > 12) * 10,
            (dy.sum() / max(path.sum(), 1e-6)),
        ]
    )


def train(root=ROOT):
    check(root / "nist17.mp4", NIST)
    cap = cv2.VideoCapture(str(root / "nist17.mp4"))
    x, y = [], []
    hashes = set()
    for t in [a - 0.25 for a, _, _ in REACHES["shaft"]] + [
        39.7,
        45.85,
        51.5,
        57.3,
        62.8,
    ]:
        x.append(recurrence(list(clip(cap, t, 60))))
        y.append(1)
    cap.release()
    for take in range(8):
        for first in (0, *regions(1, take, root)):
            x.append(recurrence(list(kit_frames(root, 1, take, first, hashes))))
            y.append(1 if first else -1)
    x, y = np.array(x), np.array(y)
    w = classifier(x, y)
    # Abstain within half the nearest positive training example's margin.
    scores = x @ w[:-1] + w[-1]
    kind = np.asarray(
        ["shaft"] * len(REACHES["shaft"])
        + ["thread"] * (len(y) - len(REACHES["shaft"]))
    )
    threshold = np.array(
        [
            max(0.0, 0.5 * float(scores[(y == 1) & (kind == k)].min()))
            for k in ("shaft", "thread")
        ]
    )
    np.savez(GATE, weights=w, threshold=threshold)
    GATE.with_suffix(".json").write_text(
        json.dumps(
            {
                "weights_sha256": hashlib.sha256(GATE.read_bytes()).hexdigest(),
                "threshold": threshold.tolist(),
                "nist17": NIST,
                "kit_train_frames": sorted(hashes),
                "labels": y.tolist(),
            },
            indent=2,
        )
    )
    print("train scores", np.round(x @ w[:-1] + w[-1], 2))


def evidence(frames, turning):
    with np.load(GATE, allow_pickle=False) as data:
        return float(
            np.r_[recurrence(frames), 1] @ data["weights"]
            - data["threshold"][int(turning)]
        )


if __name__ == "__main__":
    train()
