"""Recoverable calibration observations, independent of the active rig file."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import charuco
from .geometry import check_cameras


def write(path, cfg, pairs, size, ka, kb, length, is_charuco):
    """Replace only this session's snapshot. Missing ChArUco IDs stay NaN."""
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.savez(f, version=1, resolution=cfg["resolution"], size=size,
                 front_serial=cfg["front_serial"], side_serial=cfg["side_serial"],
                 front_K=ka, side_K=kb, target=charuco.NAME if is_charuco else "apriltag_36h11_0",
                 length_m=length, pairs=np.asarray(pairs, dtype=np.float32))
    Path(f.name).replace(path)


def read(path, cfg):
    if path.suffix != ".npz":
        raise ValueError("续采和离线求解需要 .npz 角点文件，CSV 只有统计信息")
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    if data["version"] != 1 or data["resolution"] != cfg["resolution"]:
        raise ValueError("角点文件版本或分辨率不匹配")
    size = tuple(map(int, data["size"]))
    check_cameras(data, cfg, size, None, None)
    if data["target"] not in (charuco.NAME, "apriltag_36h11_0"):
        raise ValueError("未知标定板类型")
    is_charuco = bool(data["target"] == charuco.NAME)
    length = float(data["length_m"])
    pairs = data["pairs"]
    if (not .03 <= length <= .8 or not len(pairs) or
            pairs.shape[1:] != (2, len(charuco.GRID) if is_charuco else 4, 2)):
        raise ValueError("缺少有效的采样位置或标定板尺寸无效")
    for k in (data["front_K"], data["side_K"]):
        if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
            raise ValueError("角点文件内参无效")
    for pair in pairs:
        valid = charuco.common(pair)
        if not (charuco.enough(valid) if is_charuco else valid.all()):
            raise ValueError("样本共同角点不足")
    return data, list(pairs), size, is_charuco, length
