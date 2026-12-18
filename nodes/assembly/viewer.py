"""Desktop display of the active physics step. No prerecorded motion."""

import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .render import Bench
from .scenes import TASKS, direction

TITLE = "GoRobot  |  MuJoCo  -  Assembly validation"
SIDE = 680
CYAN, GOLD, WHITE, MUTED = "#5ce3ed", "#ffc56d", "#f2f6fa", "#a4bacd"


@lru_cache
def font(size):
    return ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", size, index=2)


class Viewer:
    def __init__(self, arm, total, speed):
        self.arm, self.total, self.speed = arm, total, speed
        self.dt = arm.m.opt.timestep
        self.paused = self.skip = self.bulk = False
        self.drag = None
        self.camera = mj.MjvCamera()
        self.reset()
        self.options = mj.MjvOption()
        self.options.sitegroup[:] = 0
        self.options.geomgroup[3] = 0
        self.options.geomgroup[4] = 0
        arm.m.geom_group[arm.m.geom_bodyid == arm.m.nbody - 1] = 4
        arm.m.vis.global_.offwidth = arm.m.vis.global_.offheight = SIDE
        arm.m.vis.headlight.ambient[:] = [0.48, 0.51, 0.55]
        self.renderer = mj.Renderer(arm.m, SIDE, SIDE)
        # Keep the shader's EGL context on a separate thread from MuJoCo's GL context.
        self.worker = ThreadPoolExecutor(1)
        self.bench = self.worker.submit(Bench, SIDE, 4, True).result()
        self.counts = {t: [0, 0] for t in TASKS}
        cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
        cv2.resizeWindow(TITLE, SIDE * 2, SIDE + 168)
        cv2.moveWindow(TITLE, 160, 65)
        cv2.setMouseCallback(TITLE, self.mouse)

    def reset(self):
        self.camera.lookat[:] = [-0.74, -0.15, -0.06]
        self.camera.distance, self.camera.azimuth, self.camera.elevation = 1.05, 108, -20

    def mouse(self, event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONUP:
            self.drag = None
        if x >= SIDE:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag = (x, y)
        if event == cv2.EVENT_MOUSEMOVE and self.drag:
            self.camera.azimuth -= (x - self.drag[0]) * 0.4
            self.camera.elevation = np.clip(self.camera.elevation + (y - self.drag[1]) * 0.35, -89, 89)
            self.drag = (x, y)
        if event == cv2.EVENT_MOUSEWHEEL:
            self.camera.distance = np.clip(self.camera.distance * (0.9 if flags > 0 else 1.1), 0.22, 3.0)

    def close(self):
        self.worker.submit(self.bench.ctx.release).result()
        self.worker.shutdown()
        self.renderer.close()
        cv2.destroyAllWindows()

    def begin(self, row, index):
        self.row, self.index = row, index
        self.axis = direction(np.tan(np.radians(row["angles"])))
        self.skip = False
        self.start = self.last = None
        self.last_frame = None

    def events(self, delay):
        key = cv2.waitKey(max(1, int(delay * 1000)))
        try:
            visible = cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            visible = False
        if key in (27, ord("q")) or not visible:
            self.bulk = True
        elif key == 32:
            self.paused = not self.paused
        elif key == ord("n"):
            self.skip = True
        elif key == ord("r"):
            self.reset()
        elif key in (ord("="), ord("+")):
            self.speed = min(32, self.speed * 2)
        elif key == ord("-"):
            self.speed = max(0.25, self.speed / 2)

    def overview(self, pos, axis):
        arm = self.arm
        self.renderer.update_scene(arm.d, camera=self.camera, scene_option=self.options)
        scene = self.renderer.scene

        def geom(kind, center, sizes, color, normal=None):
            rotation = np.eye(3)
            if normal is not None:
                z = arm.frame @ normal
                y = np.cross(z, arm.frame[:, 0])
                y /= np.linalg.norm(y)
                rotation = np.column_stack((np.cross(y, z), y, z))
            mj.mjv_initGeom(
                scene.geoms[scene.ngeom],
                kind,
                np.array(sizes, dtype=float),
                np.asarray(center, dtype=float),
                rotation.ravel(),
                np.array([*color, 1.0], np.float32),
            )
            scene.ngeom += 1

        def cylinder(base, normal, lo, hi, r, color):
            center = arm.origin + arm.frame @ (base + normal * ((lo + hi) * 0.5)) * 0.001
            geom(mj.mjtGeom.mjGEOM_CYLINDER, center, [r * 0.001, (hi - lo) * 0.0005, 0], color, normal)

        box = mj.mjtGeom.mjGEOM_BOX
        steel = (0.48, 0.58, 0.69)
        dark = (0.11, 0.18, 0.26)
        geom(box, [-0.75, 0, -0.382], [0.68, 0.64, 0.029], dark)
        geom(box, [-0.915, 0.069, -0.08], [0.078, 0.067, 0.273], steel)
        bore = np.array(self.row["bore"])
        r = self.row["diameter"] / 2
        foot = arm.origin + arm.frame @ (bore - 49 * self.axis) * 0.001
        geom(box, [*foot[:2], (foot[2] - 0.353) / 2], [0.022, 0.025, (foot[2] + 0.353) / 2], steel)
        geom(box, foot, [0.042, 0.042, 0.014], dark, self.axis)
        cylinder(bore, self.axis, -36, 0, r + 9, steel)
        for h in (-26, -6):
            cylinder(bore, self.axis, h - 1.5, h + 1.5, r + 9.3, (1, 0.54, 0.05))
        cylinder(pos, axis, 0, 18, r, steel)
        cylinder(pos, axis, 18, 150, 15, dark)
        for h in (22, 41):
            cylinder(pos, axis, h - 1.5, h + 1.5, 15.4, (0.03, 0.8, 0.92))
        return self.renderer.render()

    def draw(self, frame):
        progress, pos, axis, turns = frame
        pose = np.r_[pos, axis[:2] / axis[2], turns]
        zoom = self.worker.submit(self.bench.render, self.row, pose)
        left = self.overview(pos, axis)
        image = Image.new("RGB", (SIDE * 2, SIDE + 168), "#0e1c29")
        image.paste(Image.fromarray(left), (0, 78))
        image.paste(Image.fromarray(zoom.result()), (SIDE, 78))
        self.background = image
        self.depth = (self.row["bore"] - pos) @ self.axis
        self.angle = np.degrees(np.arccos(np.clip(self.axis @ axis, -1, 1)))
        self.turns = turns
        self.progress = progress
        self.display()

    def display(self, result=None):
        image = self.background.copy()
        draw = ImageDraw.Draw(image)

        def text(x, y, s, color=WHITE, size=20):
            draw.text((x, y), s, font=font(size), fill=color, anchor="lt")

        row = self.row
        task = "轴孔装配" if row["task"] == "shaft" else "螺纹旋拧"
        text(24, 22, task, CYAN, 30)
        text(186, 13, f"MuJoCo   /   AR5     •     验证 {self.index} / {self.total}")
        text(186, 45, row["id"], MUTED, 16)
        x, y = row["angles"]
        text(
            690,
            14,
            f"直径 {row['diameter']:g} mm      初始偏移 {row['offset']} mm      倾角 {x:+}° / {y:+}°",
        )
        text(
            690,
            45,
            "    ".join(
                f"{name}通过 {k}/{n}" for name, (k, n) in zip(("装配", "旋拧"), self.counts.values())
            ),
            MUTED,
            17,
        )
        status = "暂停" if self.paused else "仿真中"
        color = CYAN
        if result is not None:
            status = (
                "通过"
                if result["success"]
                else ("失败 · 干涉" if result["reason"] == "interference" else result["reason"])
            )
            color = CYAN if result["success"] else GOLD
        text(1190, 23, status, color, 23)
        y = SIDE + 78
        draw.rectangle((0, y, round(self.progress * SIDE * 2), y + 3), fill=color)
        text(
            24,
            y + 15,
            f"插入深度   {max(0.0, self.depth):.2f} mm       主轴   {max(0.0, self.turns):.2f} 圈       轴线夹角   {self.angle:.2f}°",
            GOLD,
            22,
        )
        text(1180, y + 15, f"{self.speed:g} ×", CYAN, 22)
        text(
            24,
            y + 55,
            "空格  暂停 / 继续       N  快进本例       +/-  调速       左图拖动旋转 · 滚轮缩放       R  重置视角       Esc  关闭窗口并后台完成验证",
            MUTED,
            17,
        )
        cv2.imshow(TITLE, cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))

    def step(self, i, n, trace):
        try:
            self._step(i, n, trace)
        except ValueError as exc:
            raise RuntimeError("Assembly display failed") from exc

    def _step(self, i, n, trace):
        if self.bulk or (self.skip and i != n - 1):
            return
        if self.start is not None and i != n - 1 and (i - self.last) * self.dt < self.speed / 32:
            return
        arm = self.arm
        frame = (
            i / (n - 1),
            (trace[:3] - arm.origin) @ arm.frame * 1000,
            trace[3:6] @ arm.frame,
            trace[-1],
        )
        self.last_frame = frame
        self.draw(frame)
        delay = (
            0
            if self.start is None or self.skip
            else (i - self.last) * self.dt / self.speed - (time.monotonic() - self.start)
        )
        self.events(delay)
        while self.paused and not self.bulk and not self.skip:
            self.draw(frame)
            self.events(0.04)
        self.last = i
        self.start = time.monotonic()

    def end(self, result):
        counters = self.counts[self.row["task"]]
        counters[0] += int(result["success"])
        counters[1] += 1
        if self.bulk:
            return
        if self.last_frame is None:
            self.background = Image.new("RGB", (SIDE * 2, SIDE + 168), "#0e1c29")
            self.depth = self.angle = self.turns = self.progress = 0.0

        self.display(result)
        until = time.monotonic() + min(1.5, 0.7 / self.speed)
        while not self.bulk and (self.paused or (not self.skip and time.monotonic() < until)):
            self.events(0.03)
        self.paused = False
