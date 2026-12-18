"""Live bimanual trials and compact MP4 exports from the same simulator."""

import argparse
import time
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .evaluate import cases, judge
from .learn import load
from .rig import Robot
from .task import execute

W, H = 1440, 864
TITLE = "GoRobot  |  AR5 + RH56E2  |  Bimanual validation"
INK, MUTED, BLUE, AMBER = "#f2f5fa", "#a7bccd", "#50d7f6", "#ffba64"
PHASES = {
    "reach": "双臂接近",
    "grip": "双手抓握",
    "align": "协同对准",
    "engage": "入孔",
    "insert": "压入",
    "drive": "右腕旋紧",
    "return": "棘轮回程",
    "hold": "保持",
}


@lru_cache
def font(size):
    return ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", size, index=2)


class Display:
    def __init__(self, robot, speed, movie=None):
        self.movie = movie
        self.speed = speed
        self.paused = self.quit = self.skip = False
        self.counts = {t: [0, 0] for t in ["shaft", "thread"]}
        m = robot.m
        m.vis.global_.offwidth, m.vis.global_.offheight = 960, 684
        m.vis.headlight.ambient[:] = [0.42, 0.46, 0.5]
        self.renderer = mj.Renderer(m, 684, 960, max_geom=1600)
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3] = 0
        self.opt.sitegroup[:] = 0
        self.cam = mj.MjvCamera()
        self.zoom = mj.MjvCamera()
        self.zoom.azimuth, self.zoom.elevation = 172, -18
        self.drag = None
        self.reset()
        if movie:
            # Loading PyAV before OpenCV can hang Qt's X11 window creation.
            import av

            self.frame = av.VideoFrame.from_ndarray
            self.file = av.open(str(movie), "w")
            self.stream = self.file.add_stream("libx264", rate=25)
            self.stream.width, self.stream.height = W, H
            self.stream.pix_fmt = "yuv420p"
            self.stream.options = {"crf": "17", "preset": "fast"}
        else:
            cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
            cv2.resizeWindow(TITLE, W, H)
            cv2.moveWindow(TITLE, 150, 70)
            cv2.setMouseCallback(TITLE, self.mouse)

    def reset(self):
        self.cam.lookat[:] = [-0.64, 0, -0.064]
        self.cam.azimuth, self.cam.elevation, self.cam.distance = 169, -29, 0.92

    def mouse(self, event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONUP:
            self.drag = None
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag = x, y
        if event == cv2.EVENT_MOUSEMOVE and self.drag:
            self.cam.azimuth -= (x - self.drag[0]) * 0.36
            self.cam.elevation = np.clip(self.cam.elevation + (y - self.drag[1]) * 0.32, -88, 88)
            self.drag = x, y
        if event == cv2.EVENT_MOUSEWHEEL:
            self.cam.distance = np.clip(self.cam.distance * (0.9 if flags > 0 else 1.1), 0.25, 2.0)

    def close(self):
        self.renderer.close()
        if self.movie:
            for packet in self.stream.encode():
                self.file.mux(packet)
            self.file.close()
        else:
            cv2.destroyAllWindows()

    def events(self, seconds):
        if self.movie:
            return
        try:
            key = cv2.waitKey(max(1, round(1000 * seconds)))
            if cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                key = 27
        except cv2.error:
            key = 27
        if key in (27, ord("q")):
            self.quit = True
        elif key == 32:
            self.paused = not self.paused
        elif key == ord("n"):
            self.skip = True
        elif key == ord("r"):
            self.reset()
        elif key in (ord("="), ord("+")):
            self.speed = min(self.speed * 2, 16.0)
        elif key == ord("-"):
            self.speed = max(self.speed / 2, 0.25)

    def picture(self, r, s, cam):
        self.renderer.update_scene(r.d, camera=cam, scene_option=self.opt)
        if s.task == "thread":
            # Render a helix on the independently rotating fastener, not on the wrench.
            scene = self.renderer.scene
            p = r.d.geom("peg")
            for g in scene.geoms[: scene.ngeom]:
                if g.objid == p.id and g.objtype == mj.mjtObj.mjOBJ_GEOM:
                    g.size[0] -= 0.00042
            points = self.helix @ p.xmat.reshape(3, 3).T + p.xpos
            for a, b in pairwise(points):
                g = scene.geoms[scene.ngeom]
                mj.mjv_initGeom(
                    g, mj.mjtGeom.mjGEOM_CAPSULE, self.zero, self.zero, self.eye, self.silver
                )
                mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, 0.00039, a, b)
                scene.ngeom += 1
        return self.renderer.render()

    def begin(self, s, idx, total):
        self.skip = False
        self.idx, self.total = idx, total
        self.last = None
        self.image = None
        self.zero = np.zeros(3)
        self.eye = np.eye(3).ravel()
        self.silver = np.array([0.45, 0.56, 0.7, 1.0], np.float32)
        z = np.linspace(-23.5, 23.5, round(47 / s.pitch * 24))
        theta = z * 2 * np.pi / s.pitch
        radius = s.diameter * 0.5 - 0.24
        self.helix = np.stack([radius * np.cos(theta), radius * np.sin(theta), z], axis=1) * 0.001
        self.zoom.lookat[:] = s.center
        self.zoom.distance = 0.195

    def draw(self, r, s, j, n, stage, turn, depth, radius):
        image = Image.new("RGB", (W, H), "#0b1926")
        image.paste(Image.fromarray(self.picture(r, s, self.cam)), (0, 84))
        self.zoom.lookat[:] = s.center + s.frame @ (0.5 * (r.d.qpos[38:41] + r.d.qpos[41:44]))
        close = self.picture(r, s, self.zoom)
        image.paste(
            Image.fromarray(cv2.resize(close, (480, 342), interpolation=cv2.INTER_AREA)), (960, 84)
        )
        panel = ImageDraw.Draw(image)

        def label(x, y, words, size=21, color=INK):
            panel.text((x, y), words, font=font(size), fill=color, anchor="lt")

        name = "螺纹旋拧" if s.task == "thread" else "轴孔装配"
        label(28, 21, name, 34, BLUE)
        label(220, 16, "双臂 · 双手    /    AR5 + RH56E2", 23)
        label(220, 51, "MuJoCo     •     真人视频动作学习     /     导向工位", 16, MUTED)
        label(784, 25, f"{self.idx:04d}  /  {self.total}", 23, MUTED)
        label(990, 26, PHASES[stage], 25)
        label(1290, 27, "暂停" if self.paused else f"{self.speed:g} ×", 22, BLUE)
        label(989, 449, f"直径  {s.diameter:g} mm", 22)
        label(1206, 449, f"倾角  {s.angle:+}° / {s.tilt:+}°", 22)
        offset = np.hypot(s.offsets[0][0], s.offsets[0][2])
        label(989, 497, f"偏移  {offset:.0f} mm", 22)
        if s.task == "thread":
            label(1206, 497, f"螺距  {s.pitch:g} mm", 22)
        panel.line((990, 549, 1408, 549), fill="#2c475e", width=2)
        for i, (title, value) in enumerate(
            [
                ("插入深度", f"{max(0.0, depth):.2f} mm"),
                ("轴线偏心", f"{radius:.2f} mm"),
                ("螺纹转数", f"{turn:.3f} 圈"),
                (
                    "手柄接触点",
                    "  /  ".join(
                        str(np.count_nonzero(r.d.contact.geom == r.m.geom(k + "_grip").id))
                        for k in ("left", "right")
                    ),
                ),
            ]
        ):
            x, y = 989 + 217 * (i % 2), 574 + 94 * (i // 2)
            label(x, y, title, 17, MUTED)
            label(x, y + 30, value, 26, AMBER if i % 2 == 0 else BLUE)
        panel.rectangle((0, 768, round(W * j / (n - 1)), 772), fill=BLUE)
        label(24, 791, "蓝色 · 右手驱动", 20, BLUE)
        label(233, 791, "橙色 · 左手稳持", 20, AMBER)
        if not self.movie:
            label(
                24,
                830,
                "空格 暂停     +/- 调速     N 快进本例     拖动旋转 · 滚轮缩放     R 重置     Esc 关闭",
                17,
                MUTED,
            )
        else:
            label(24, 830, "双手接触驱动    /    被动滑台与单向棘轮    /    仿真验证", 17, MUTED)
        self.image = image
        self.present()

    def present(self, result=None):
        if self.quit:
            return
        image = self.image.copy()
        panel = ImageDraw.Draw(image)
        if result is not None:
            panel.rectangle((975, 0, W, 82), fill="#0b1926")
            panel.text(
                (990, 23),
                ("未通过 · 转数" if result == "rotation" else result) or "通过",
                font=font(26),
                fill=AMBER if result else BLUE,
                anchor="lt",
            )
        for y, (name, (ok, total)) in enumerate(zip(("轴孔装配", "螺纹旋拧"), self.counts.values())):
            panel.text(
                (990, 786 + 35 * y),
                f"{name}      通过 {ok} / {total}",
                font=font(20),
                fill=INK,
                anchor="lt",
            )
        if self.movie:
            for packet in self.stream.encode(self.frame(np.asarray(image), format="rgb24")):
                self.file.mux(packet)
        else:
            cv2.imshow(TITLE, cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))

    def step(self, r, s, j, n, *values):
        if self.quit or self.skip:
            return
        if self.last is not None and j - self.last < max(1, round(self.speed * 2)) and j != n - 1:
            return
        args = (r, s, j, n, *values)
        self.draw(*args)
        delay = (
            0
            if self.last is None
            else (j - self.last) * 0.02 / self.speed - (time.monotonic() - self.start)
        )
        self.events(delay)
        while self.paused and not self.quit and not self.skip:
            self.draw(*args)
            self.events(0.05)
        self.last = j
        self.start = time.monotonic()

    def end(self, s, reason):
        counts = self.counts[s.task]
        counts[0] += int(not reason)
        counts[1] += 1
        if self.quit or self.skip:
            return
        if self.image is None:
            self.image = Image.new("RGB", (W, H), "#0b1926")
        if self.movie:
            for _ in range(24):
                self.present(reason)
        else:
            self.present(reason)
            end = time.monotonic() + 0.75
            while (time.monotonic() < end or self.paused) and not self.quit and not self.skip:
                self.events(0.03)
        self.paused = False


def show(split, count, speed, movie, indices=None):
    robot = Robot()
    policy = load()
    tasks = list(cases(split, count))
    if indices is not None:
        tasks = [tasks[i] for i in indices] + [tasks[count + i] for i in indices]
        count = len(indices)
    display = Display(robot, speed, movie)
    try:
        for i, s in enumerate(x for pair in zip(tasks[:count], tasks[count:]) for x in pair):
            display.begin(s, i + 1, len(tasks))
            try:
                result = execute(robot, s, policy, watch=display.step)
                reason = judge(s, result)
            except ValueError as error:
                reason = str(error)
            display.end(s, reason)
            print(i + 1, s.task, reason or "PASS", flush=True)
            if display.quit:
                break
    finally:
        display.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=840)
    p.add_argument("--speed", type=float, default=2.0)
    p.add_argument("--movie", type=Path)
    p.add_argument("--split", choices=["dev", "val"], default="val")
    p.add_argument("--indices", nargs="+", type=int, help="按每项任务内从零开始的编号挑选案例")
    a = p.parse_args()
    if a.indices and any(not 0 <= k < a.count for k in a.indices):
        p.error("invalid case index")
    if not 0.25 <= a.speed <= 16:
        p.error("Speed must be between .25 and 16")
    show(a.split, a.count, a.speed, a.movie, a.indices)
