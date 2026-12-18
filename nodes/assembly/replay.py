"""High-resolution replay of predicted trajectories with the original input views."""

import argparse
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .arm import Arm
from .data import manifest, prefix
from .evaluate import score
from .policy import predict
from .render import Bench
from .scenes import TASKS, direction

FONTS = Path("/usr/share/fonts/opentype/noto")
INK, MUTED, CYAN, GOLD = "#eff5fa", "#9bb2c4", "#5ce3ed", "#ffc56d"


def label(draw, xy, text, size=22, fill=INK, bold=False):
    weight = "Bold" if bold else "Regular"
    font = ImageFont.truetype(str(FONTS / f"NotoSansCJK-{weight}.ttc"), size, index=2)
    draw.text(xy, text, font=font, anchor="lt", fill=fill)


def replay(bench, arm, model, folder, scene):
    task = scene["task"]
    frames = prefix(folder / (scene["id"] + ".mp4"))
    actions = predict(model, task, frames)
    trace, _, _ = arm.execute(np.asarray(scene["start"]), actions)
    result = score(scene, trace)
    print(scene["id"], result, flush=True)
    base = Image.new("RGB", (1600, 900), "#0d1b28")
    panel = ImageDraw.Draw(base)
    label(panel, (944, 44), "GoRobot    /    AR5    •    MuJoCo", 23, CYAN)
    label(panel, (944, 97), "轴孔装配" if task == "shaft" else "螺纹旋拧", 48, INK, True)
    label(panel, (1332, 119), "独立验证   /   仿真回放", 21, MUTED)
    d = scene["diameter"]
    x, y = scene["angles"]
    for i, (name, value) in enumerate(
        [
            ("公称直径", f"{d:g} mm"),
            ("工具初始偏移", f"{scene['offset']} mm"),
            ("装配倾角 X / Y", f"{x:+}°  /  {y:+}°"),
        ]
    ):
        label(panel, (944 + 205 * i, 190), name, 20, MUTED)
        label(panel, (944 + 205 * i, 226), value, 28, INK, True)
    label(panel, (944, 300), "模型输入   /   双视角第 5 帧", 21, MUTED)
    base.paste(Image.fromarray(frames[-1]).resize((608, 304), Image.Resampling.LANCZOS), (944, 342))
    label(panel, (944, 690), "插入深度", 20, MUTED)
    label(panel, (1150, 690), "主轴圈数", 20, MUTED)
    label(panel, (1356, 690), "轴线夹角", 20, MUTED)
    n = direction(np.tan(np.radians(scene["angles"])))
    for k in range(135):
        t = min(max(k - 7, 0) / 30, len(trace) / 1000 - 0.001)
        row = trace[round(t * 1000)]
        axis = row[3:6]
        pose = np.r_[row[:3], axis[:2] / axis[2], row[-1]]
        image = base.copy()
        image.paste(Image.fromarray(bench.render(scene, pose)))
        draw = ImageDraw.Draw(image)
        depth = (scene["bore"] - row[:3]) @ n
        angle = np.degrees(np.arccos(np.clip(n @ axis, -1, 1)))
        for i, value in enumerate(
            (f"{max(depth, 0):.2f} mm", f"{max(0.0, row[-1]):.2f}", f"{angle:.2f}°")
        ):
            label(draw, (944 + 206 * i, 728), value, 30, GOLD, True)
        draw.rectangle((944, 800, 1552, 804), fill="#324356")
        draw.rectangle((944, 800, 944 + round(608 * t * 1000 / (len(trace) - 1)), 804), fill=CYAN)
        label(draw, (944, 832), scene["id"], 18, MUTED)
        status = "执行中" if t < 3.6 else ("通过" if result["success"] else "干涉")
        label(draw, (1470, 829), status, 22, CYAN if status != "干涉" else GOLD, True)
        yield np.asarray(image)


def movie(root, split, indices):
    bench, arm = Bench(900, 12, True), Arm()
    rows = manifest(root, split)
    with (
        av.open(str(root / f"{split}-replay.mp4"), "w") as container,
        np.load(root / "policy.npz") as model,
    ):
        stream = container.add_stream("libx264", rate=30)
        stream.width, stream.height, stream.pix_fmt = 1600, 900, "yuv420p"
        stream.options = {"crf": "16", "preset": "fast"}
        for task in TASKS:
            group = [r for r in rows if r["task"] == task]
            for i in indices:
                for frame in replay(bench, arm, model, root / split, group[i]):
                    for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                        container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=["dev", "val"])
    p.add_argument("indices", nargs="+", type=int)
    args = p.parse_args()
    movie(args.root, args.split, args.indices)
