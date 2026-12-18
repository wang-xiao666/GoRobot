"""Read RGB windows of a held-out KIT operator from the first task of their ZIP."""

import argparse
import json
import re
import struct
import urllib.request
import zipfile
import zlib
from pathlib import Path

from .fetch import URL
from .learn import LABELS, check

ROOT = Path("build/human")


def regions(subject, take, root=ROOT):
    check(root / "kit_gt.zip", LABELS)
    with zipfile.ZipFile(root / "kit_gt.zip") as z:
        name = f"bimacs_rgbd_data_ground_truth/subject_{subject}/task_6_w_hard_drive/take_{take}.json"
        label = json.loads(z.read(name))["right_hand"]
    for a, code, b in zip(label[::2], label[1::2], label[2::2]):
        if code == 11 and b - a >= 60:
            yield (a + b) // 2 - 30


def directory(subject, take, root=ROOT):
    return (root if subject == 1 else root / f"subject_{subject}") / f"take_{take}"


def fetch(subject=2):
    needed = {
        (i, j)
        for i in range(10)
        for start in [0, *regions(subject, i)]
        for j in range(start, start + 60)
    }
    with urllib.request.urlopen(
        URL + f"bimacs_rgbd_data_subject_{subject}.zip", timeout=120
    ) as src:
        while needed:
            h = struct.unpack("<4s5H3I2H", src.read(30))
            if h[0] != b"PK\x03\x04" or h[2] & 8 or h[7] > 2_000_000:
                raise ValueError("unexpected KIT record")
            name = src.read(h[-2]).decode()
            src.read(h[-1])
            data = src.read(h[7])
            match = re.fullmatch(
                rf"bimacs_rgbd_data/subject_{subject}/task_6_w_hard_drive/take_([0-9])/rgb/chunk_\d+/frame_(\d+)\.png",
                name,
            )
            if not match:
                continue
            pair = tuple(map(int, match.groups()))
            if pair not in needed:
                continue
            raw = zlib.decompress(data, -15) if h[3] == 8 else data
            if zlib.crc32(raw) != h[6]:
                raise ValueError("bad KIT frame")
            out = directory(subject, pair[0])
            out.mkdir(exist_ok=True, parents=True)
            (out / f"{pair[1]}.png").write_bytes(raw)
            needed.remove(pair)
            if len(needed) % 180 == 0:
                print("remaining", len(needed), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--subject", type=int, choices=[2, 5], default=2)
    fetch(p.parse_args().subject)
