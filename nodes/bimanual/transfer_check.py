"""Compare selectors on the same held-out recordings, never fitting on the latter."""

import hashlib
import json

import cv2
import numpy as np

from .demonstrations import ROOT, WEIGHTS, classifier, feature, training_clips
from .verification import NIST_TEST, demonstrations


def compare():
    cap = cv2.VideoCapture(str(ROOT / "nist17.mp4"))
    try:
        x, y = map(np.array, zip(*training_clips(cap, ROOT, set())))
    finally:
        cap.release()
    with np.load(WEIGHTS) as w:
        both = w["selector"]
    np.testing.assert_allclose(classifier(x, y), both)
    nist = classifier(x[:14], y[:14])
    designs = {"nist_only": nist, "nist_and_kit": both}
    rows = []
    for i, (name, frames) in enumerate(demonstrations()):
        z = np.r_[feature(frames), 1.0]
        row = {"source": name, "expected": "shaft" if i < len(NIST_TEST) else "thread"}
        for key, beta in designs.items():
            row[key] = "thread" if z @ beta > 0 else "shaft"
        rows.append(row)
    summary = {"weights_sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()}
    for key in designs:
        summary[key] = {
            task: sum(r[key] == r["expected"] == task for r in rows)
            for task in ["shaft", "thread"]
        }
    print(summary)
    summary["clips"] = rows
    (ROOT / "transfer-check.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    compare()
