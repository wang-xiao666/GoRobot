"""Check all real source frames, including those outside selected intervals."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .learn import MODEL, NIST, check, kit, motion, predict

NTB = "13e76bb2a0cd3a08a3bd6f9dad8262a0b2931fdde451a95703eee62b1a81c0b9"


def inspect(root, video_policy=False, supplement=False):
    seen = set()
    stats = {}
    for split, video, takes, expected in [
        ("train", "nist17.mp4", range(8), NIST),
        ("test", "ntb.mp4", [8, 9], NTB),
    ]:
        check(root / video, expected)
        current = set()
        n = 0

        def add(bgr, current=current):
            current.add(hashlib.sha256(bgr).digest())

        cap = cv2.VideoCapture(str(root / video))
        while True:
            ok, image = cap.read()
            if not ok:
                break
            add(image)
            n += 1
        if n != int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
            raise ValueError("frame count")
        cap.release()
        stats[split] = {video: n}
        for take in takes:
            images = list((root / f"take_{take}").glob("*.png"))
            if not images:
                raise ValueError("missing sequence")
            for p in images:
                add(cv2.imread(str(p)))
            stats[split][f"take_{take}"] = len(images)
        if split == "test" and video_policy:
            from .extra import directory, regions

            for person in [2, 5] if supplement else [2]:
                for take in range(10):
                    indices = {
                        i
                        for first in (0, *regions(person, take, root))
                        for i in range(first, first + 60)
                    }
                    for i in indices:
                        image = cv2.imread(
                            str(directory(person, take, root) / f"{i}.png")
                        )
                        if image is None:
                            raise ValueError("missing KIT holdout frame")
                        add(image)
                    stats[split][f"subject_{person}/take_{take}"] = len(indices)
        if seen & current:
            raise ValueError("overlap between splits")
        seen.update(current)
    stats["overlap"] = 0
    # Additional unseen transport intervals on a different board, no refitting.
    cap = cv2.VideoCapture(str(root / "ntb.mp4"))
    mae = []
    linear = []
    with np.load(MODEL.with_name("video.npz") if video_policy else MODEL) as weights:
        for a, b in [(20.15, 21.42), (25.25, 26.44), (32.82, 34.14), (36.93, 38.12)]:
            cap.set(cv2.CAP_PROP_POS_MSEC, a * 1000)
            frames = [
                cv2.resize(
                    cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2GRAY),
                    (320, 180),
                    interpolation=cv2.INTER_AREA,
                )
                for _ in range(round((b - a) * 30))
            ]
            y = motion(frames)
            t = np.linspace(0, 1, len(y))
            mae.append(np.mean(abs(y - predict(weights["shaft"], t))))
            linear.append(np.mean(abs(y - t)))
        reach, baseline = [], []
        for take in (8, 9):
            for k, y in kit(root, take, set()):
                t = np.linspace(0, 1, len(y))
                reach.append(np.mean(abs(y - predict(weights[k], t))))
                baseline.append(np.mean(abs(y - t)))
    cap.release()
    stats["nist22_transport_mae"] = np.mean(mae)
    stats["nist22_linear_mae"] = np.mean(linear)
    stats["kit_reach_mae"] = np.mean(reach)
    stats["kit_linear_mae"] = np.mean(baseline)
    print(stats)
    filename = "video-audit.json" if video_policy else "data-audit.json"
    (root / filename).write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--supplement", action="store_true")
    args = parser.parse_args()
    inspect(Path("build/human"), args.video or args.supplement, args.supplement)
