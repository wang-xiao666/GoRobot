"""Show the actual RGB input clip, inferred action, and live paired trials."""

import argparse
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

from .demonstrations import clip
from .policy import infer
from .rig import Robot
from .verification import demonstration, jobs, run_trial
from .view import AMBER, BLUE, INK, MUTED, Display, font


class VideoDisplay(Display):
    def prepare(self, name, frames, policy):
        self.name = name
        self.label = {"abstain": "未执行", "thread": "旋拧", "shaft": "插入"}[
            policy.action
        ]
        self.current_frame = 0
        self.thumbnails = []
        for f in frames:
            h, w = f.shape[:2]
            scale = min(224 / w, 180 / h)
            size = (round(w * scale), round(h * scale))
            arr = cv2.resize(f, size, interpolation=cv2.INTER_AREA)
            self.thumbnails.append(
                Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
            )

    def draw(self, r, s, j, n, stage, turn, depth, radius):
        self.current_frame = int((j * 0.02 * 30) % 60)
        super().draw(r, s, j, n, stage, turn, depth, radius)

    def present(self, result=None):
        # The two-second input loops for reference while the physics advances.
        panel = ImageDraw.Draw(self.image)
        panel.rectangle((217, 46, 775, 80), fill="#0b1926")
        panel.text(
            (220, 51),
            "真人示范输入    /    模型选动作    /    导向工位",
            font=font(16),
            fill=MUTED,
            anchor="lt",
        )
        thumb = self.thumbnails[getattr(self, "current_frame", 0)]
        top = 752 - thumb.height - 62
        panel.rectangle(
            (14, top - 4, 246, 753), fill="#102333", outline="#577186", width=1
        )
        self.image.paste(thumb, (18, top))
        panel.text(
            (25, 701), f"输入   {self.name}", fill=INK, font=font(16), anchor="lt"
        )
        panel.text(
            (25, 726),
            f"模型选择    {self.label}",
            fill=BLUE if self.label == "插入" else AMBER,
            font=font(19),
            anchor="lt",
        )
        super().present(result)


def read_video(path, start):
    cap = cv2.VideoCapture(str(path))
    try:
        frames = list(clip(cap, start, 60))
        return "RGB", frames
    finally:
        cap.release()


def show(indices, speed, movie, swapped, user_clip=None):
    robot = Robot()
    scenes = list(jobs(840, swapped))
    display = VideoDisplay(robot, speed, movie)
    try:
        for j, i in enumerate(k for idx0 in indices for k in (2 * idx0, 2 * idx0 + 1)):
            scene, idx = scenes[i]
            name, frames = user_clip if user_clip is not None else demonstration(idx)
            policy = infer(frames)
            display.prepare(name, frames, policy)
            display.begin(scene, j + 1, 2 * len(indices))
            row = run_trial(robot, scene, policy, display.step)
            display.end(scene, row["reason"])
            print(
                i // 2,
                scene.task,
                name,
                row["decision"],
                row["reason"] or "PASS",
                flush=True,
            )
            if display.quit:
                break
    finally:
        display.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--indices", type=int, nargs="+", default=range(840))
    p.add_argument("--speed", type=float, default=2)
    p.add_argument("--movie", type=Path)
    p.add_argument("--swap", action="store_true", help="交换两项任务的真人示范")
    p.add_argument("--input", type=Path, help="使用同一段视频在两个工位上测试")
    p.add_argument("--start", type=float, default=0, help="输入视频起始秒")
    a = p.parse_args()
    if a.input and a.swap:
        p.error("choose either --swap or --input")
    if a.input and isinstance(a.indices, range):
        a.indices = [0]
    if not 0.25 <= a.speed <= 16 or not all(0 <= i < 840 for i in a.indices):
        p.error("invalid speed or index")
    show(
        a.indices,
        a.speed,
        a.movie,
        a.swap,
        read_video(a.input, a.start) if a.input else None,
    )
