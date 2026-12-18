"""Render whole episodes before splitting into any temporal features."""

import hashlib
import json
from pathlib import Path

import av
import numpy as np

from .scenes import FPS, OBS, SIDE, TASKS, expert, motion, observation, scenes


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(path, frames, fps=FPS):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.options = {"preset": "ultrafast", "crf": "12", "threads": "3"}
        stream.pix_fmt = "yuv444p"
        for i, rgb in enumerate(frames):
            if i == 0:
                stream.height, stream.width = rgb.shape[:2]
            for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def prefix(path):
    with av.open(str(path)) as inp:
        frames = []
        for f in inp.decode(video=0):
            if (f.width, f.height) != (2 * SIDE, SIDE):
                raise ValueError("Expected calibrated 2-view video")
            frames.append(f.to_ndarray(format="rgb24"))
            if len(frames) == OBS:
                return frames
    raise ValueError("Incomplete observation")


def generate(root, split, count, seed):
    from .render import Bench

    directory = root / split
    directory.mkdir(exist_ok=False, parents=True)
    bench = Bench()
    rows = []
    for task in TASKS:
        for i, scene in enumerate(scenes(split, task, count, seed)):
            path = directory / (scene["id"] + ".mp4")
            poses = observation(scene)
            if split == "train":
                poses = np.vstack((poses, motion(poses[-1], expert(scene))))
                # Demonstrator's measured motion, relative to the last observation.
                label = directory / (scene["id"] + ".npy")
                np.save(label, poses[OBS:] - poses[OBS - 1])
                scene["actions_sha256"] = digest(label)
            encode(path, (bench.render(scene, p) for p in poses))
            scene["sha256"] = digest(path)
            scene["prefix_sha256"] = hashlib.sha256(b"".join(prefix(path))).hexdigest()
            rows.append(scene)
            if i % 50 == 0:
                print(split, task, i, flush=True)
    (directory / "manifest.json").write_text(json.dumps(rows, indent=2))


def manifest(root, split):
    return json.loads((root / split / "manifest.json").read_text())


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=("train", "dev", "val"))
    p.add_argument("count", type=int, help="episodes per task")
    p.add_argument("--seed", type=int, default=72631)
    args = p.parse_args()
    generate(args.root, args.split, args.count, args.seed)
