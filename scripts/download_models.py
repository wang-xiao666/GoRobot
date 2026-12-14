#!/usr/bin/env python3
"""Download Google MediaPipe Tasks model bundles, checking the pinned digest."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

DEST = Path(__file__).resolve().parents[1] / "models" / "mediapipe"
BASE = "https://storage.googleapis.com/mediapipe-models"


def download(name, digest):
    target = DEST / name
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
        print("Verified", name)
        return
    group = "pose_landmarker" if name.startswith("pose_") else "hand_landmarker"
    url = f"{BASE}/{group}/{target.stem}/float16/1/{name}"
    print("Downloading", url, flush=True)
    with urlopen(url, timeout=90) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA256 mismatch for {name}")
    target.write_bytes(data)


if __name__ == "__main__":
    for line in (DEST / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        download(name, digest)
