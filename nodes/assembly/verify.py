"""Decode every frame and check for duplicates across partitions, including demo tails."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av

from .data import digest, manifest
from .scenes import OBS


def hashes(job):
    root, split, row = job
    video = root / split / (row["id"] + ".mp4")
    if digest(video) != row["sha256"]:
        raise ValueError(f"Video checksum mismatch {video}")
    frames = []
    first = hashlib.sha256()
    with av.open(str(video)) as inp:
        inp.streams.video[0].thread_count = 1
        for i, frame in enumerate(inp.decode(video=0)):
            rgb = frame.to_ndarray(format="rgb24").tobytes()
            frames.append(hashlib.sha256(rgb).digest())
            if i < OBS:
                first.update(rgb)
    if first.hexdigest() != row["prefix_sha256"] or len(frames) != (
        OBS + 53 if split == "train" else OBS
    ):
        raise ValueError(f"Prefix or length mismatch {video}")
    return frames


def verify(root):
    previous = set()
    result = {}
    with ProcessPoolExecutor(10) as pool:
        for split in ("train", "dev", "val"):
            rows = manifest(root, split)
            current = set()
            count = 0
            for episode in pool.map(hashes, [(root, split, r) for r in rows], chunksize=4):
                current.update(episode)
                count += len(episode)
            overlap = len(previous & current)
            result[split] = {"frames": count, "distinct": len(current), "overlap_with_earlier": overlap}
            if overlap:
                raise ValueError(f"{overlap} shared decoded frames in {split}")
            previous.update(current)
    print(result)
    (root / "frame-audit.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    verify(p.parse_args().root)
