"""Observe the running controller and the most recent pair of sensor exposures."""

import argparse
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from nodes.bimanual import view
from nodes.bimanual.rig import Robot
from nodes.bimanual.view import AMBER, BLUE, INK, MUTED, PHASES, Display, H, W, font

from .actor import Imitation
from .camera import Cameras, helix, optics
from .evaluate import scenes
from .run import trial


class Live(Display):
    def reset(self):
        super().reset()
        self.cam.distance = 1.04

    def step(self, agent, *args):
        self.agent = agent
        super().step(*args)
        if self.quit:
            raise KeyboardInterrupt

    def end(self, s, reason):
        labels = {
            "ik": "未通过 · 逆运动学求解失败",
            "arm collision": "未通过 · 手臂碰撞",
            "lost grasp": "未通过 · 抓握丢失",
            "visual tracking lost": "未通过 · 视觉跟踪丢失",
            "lateral interference": "未通过 · 横向干涉",
            "pitch error": "未通过 · 螺距误差",
            "rotation": "未通过 · 转数",
            "joint speed": "未通过 · 关节速度",
        }
        super().end(s, labels.get(reason, reason))

    def draw(self, r, s, j, n, stage, turn, depth, radius):
        if j == 0:
            delta = (r.d.qpos[41:44] - r.d.qpos[38:41]) * 1000
            depth, radius = delta[1] + 352.0, np.hypot(delta[0], delta[2])
        self.renderer.update_scene(r.d, camera=self.cam, scene_option=self.opt)
        scene = self.renderer.scene
        helix(scene, r.m, r.d, s)
        optics(scene, r.d)
        image = Image.new("RGB", (W, H), "#0b1926")
        image.paste(Image.fromarray(self.renderer.render()), (0, 84))
        panel = ImageDraw.Draw(image)

        def label(x, y, words, size=21, color=INK):
            panel.text((x, y), words, font=font(size), fill=color, anchor="lt")

        a = self.agent
        label(24, 20, "视觉自主装配", 32, BLUE)
        label(256, 15, "双臂双手    /    AR5 + RH56E2", 23)
        label(256, 52, "MuJoCo    ·    导向工位    ·    真人视频学习动作", 16, MUTED)
        label(750, 25, f"{self.idx:04d}   /   {self.total}", 23, MUTED)
        label(988, 25, PHASES[stage], 25)
        label(1290, 27, "暂停" if self.paused else f"{self.speed:g} ×", 22, BLUE)
        for i, frame in enumerate(a.last):
            top = 86 + i * 266
            label(986, top + 6, ["01    侧视 RGB", "02    俯视 RGB"][i], 17, MUTED)
            label(1260, top + 6, f"采样  {a.samples:03d}", 17, MUTED)
            # Display a central crop of the actual input; no labels on sensor data.
            crop = cv2.resize(frame[96:-96], (432, 226), interpolation=cv2.INTER_AREA)
            image.paste(Image.fromarray(crop), (984, top + 32))
        shaft = a.kind == "shaft"
        label(986, 636, "视觉识别", 17, MUTED)
        label(1206, 636, "测得轴径" if shaft else "测得螺距", 17, MUTED)
        label(986, 667, "轴孔装配" if shaft else "螺纹旋拧", 25, BLUE)
        label(1206, 667, f"{(a.diameter if shaft else a.pitch):.2f} mm", 25, AMBER)
        label(
            986,
            718,
            f"视觉转数    {a.turns:.3f} 圈"
            if not shaft
            else f"视觉轴向进给    {352 + a.trace[-1][4] - a.trace[-1][1]:.2f} mm",
            20,
        )
        label(26, 790, "蓝色 · 右手驱动", 20, BLUE)
        label(242, 790, "橙色 · 左手稳持", 20, AMBER)
        label(471, 790, f"仿真评分    深度 {depth:.2f} mm    偏心 {radius:.2f} mm", 19)
        label(
            26,
            830,
            "空格 暂停     +/- 调速     N 快进本例     拖动旋转 · 滚轮缩放     R 重置     Esc 关闭"
            if not self.movie
            else "双手接触驱动    /    被动滑台与单向棘轮    /    右侧为控制器最近一次采样的画面",
            17,
            MUTED,
        )
        self.image = image
        self.present()


def visible(samples, speed, movie=None):
    view.TITLE = "GoRobot  |  AR5 + RH56E2  |  RGB vision control"
    robot = Robot(optical=True)
    model = Imitation()
    display = Live(robot, speed, movie)
    sensors = Cameras(robot)
    try:
        for i, s in enumerate(samples, 1):
            display.begin(s, i, len(samples))
            result = trial(robot, sensors, s, model, watch=display.step)
            display.end(s, result["reason"])
            print(i, s.task, result["selected"], result["reason"] or "PASS", flush=True)
            yield {"scene": asdict(s), **result}
            if display.quit:
                break
    except KeyboardInterrupt:
        pass
    finally:
        sensors.close()
        display.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=840)
    p.add_argument("--indices", type=int, nargs="+")
    p.add_argument("--movie", type=Path)
    p.add_argument("--speed", type=float, default=2.0)
    args = p.parse_args()
    if (
        args.speed <= 0
        or args.count <= 0
        or any(i < 0 or i >= args.count for i in args.indices or [])
    ):
        p.error("invalid speed, count or index")
    samples = list(scenes("val", args.count))
    if args.indices is not None:
        samples = [samples[2 * i + k] for i in args.indices for k in range(2)]
    for _ in visible(samples, args.speed, args.movie):
        pass
