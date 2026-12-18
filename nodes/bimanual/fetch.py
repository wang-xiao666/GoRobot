"""Acquire the public NIST videos and only the KIT task-6 RGB sequences required."""

import json
import re
import shutil
import struct
import subprocess
import urllib.request
import zipfile
import zlib
from pathlib import Path

from .check_data import NTB
from .learn import LABELS, NIST, check

URL = "https://bimanual-actions.humanoids.kit.edu/download/"
ROOT = Path("build/human")
TASK = "subject_1/task_6_w_hard_drive"


def extract(stream, root):
    # The archive is large. Read local records up to the last required RGB
    # frame. Reject unknown ZIP variants, verify CRC and never trust paths.
    needed = set()
    with zipfile.ZipFile(root / "kit_gt.zip") as z:
        for i in range(10):
            label = json.loads(z.read(f"bimacs_rgbd_data_ground_truth/{TASK}/take_{i}.json"))
            needed.update((i, j) for j in range(label["right_hand"][-1] + 1))
    while needed:
        block = stream.read(30)
        if len(block) != 30:
            raise ValueError("Missing KIT frames")
        header = struct.unpack("<4s5H3I2H", block)
        if header[0] != b"PK\x03\x04" or header[2] & 8 or header[7] > 2000000:
            raise ValueError("Unexpected KIT archive format")
        name = stream.read(header[-2]).decode()
        stream.read(header[-1])
        data = stream.read(header[7])
        m = re.fullmatch(
            r"bimacs_rgbd_data/" + TASK + r"/take_([0-9])/rgb/chunk_\d+/frame_(\d+)\.png", name
        )
        if m:
            i, j = map(int, m.groups())
            rgb = zlib.decompress(data, -15) if header[3] == 8 else data
            if zlib.crc32(rgb) != header[6]:
                raise ValueError("Bad KIT checksum")
            target = root / f"take_{i}" / f"{j}.png"
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(rgb)
            needed.remove((i, j))


def fetch():
    ROOT.mkdir(parents=True, exist_ok=True)
    for ident, fmt, name, digest in [
        ("0_qlz1cyj0", "mp4-1208", "nist17.mp4", NIST),
        ("1_4fa830pa", "mp4-995", "ntb.mp4", NTB),
    ]:
        path = ROOT / name
        if not path.exists():
            subprocess.run(
                ["uvx", "yt-dlp", "-f", fmt, "kaltura:684682:" + ident, "-o", str(path)], check=True
            )
        check(path, digest)
    path = ROOT / "kit_gt.zip"
    if not path.exists():
        with (
            urllib.request.urlopen(URL + "bimacs_rgbd_data_ground_truth.zip", timeout=90) as src,
            path.open("wb") as dst,
        ):
            shutil.copyfileobj(src, dst)
    check(path, LABELS)
    local = ROOT / "kit_1_tail"
    if local.exists():
        with local.open("rb") as stream:
            extract(stream, ROOT)
    else:
        with urllib.request.urlopen(URL + "bimacs_rgbd_data_subject_1.zip", timeout=120) as src:
            extract(src, ROOT)


if __name__ == "__main__":
    fetch()
