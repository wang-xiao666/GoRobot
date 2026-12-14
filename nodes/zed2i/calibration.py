"""Session-only two-pose arm calibration. No controller or robot dependencies."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "docs/assets/arm-calibration.png"
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")


class Calibration:
    def __init__(self, depth):
        self.depth = depth
        self.stage = 0
        self.samples = []
        self.first = None
        self.lengths = None
        self.progress = 0.
        self.hint = "frame"

    def measure(self, pose, aspect):
        if len(pose) != 33:
            return None, "frame"
        pts = pose[11:17]
        if any(min(p["visibility"], p["presence"]) < .65 for p in pts):
            return None, "frame"
        uv = np.array([[p["x"], p["y"]] for p in pts])
        if not np.all((uv > .015) & (uv < .985)):
            return None, "frame"
        uv[:, 0] *= aspect
        span = uv[0, 0]-uv[1, 0]
        if span < .12 or abs(uv[0, 1]-uv[1, 1]) > .22*span:
            return None, "face"
        delta = np.diff(uv.reshape(3, 2, 2), axis=0)
        delta[:, 1, 0] *= -1
        size = np.linalg.norm(delta, axis=2)
        if np.any(size < .32*span) or np.any(size > 1.35*span):
            return None, "pose"
        unit = delta/size[..., None]
        if min(unit[0, :, 0]) < .92 or min(-unit[1, :, 1] if self.stage else unit[1, :, 0]) < .92:
            return None, "pose"
        field = "camera_m" if self.depth else "model_m"
        if any(p.get(field) is None or (self.depth and p.get("depth_quality", 0) < .32) for p in pts):
            return None, "depth"
        xyz = np.array([p[field] for p in pts], dtype=float).reshape(3, 2, 3)
        bones = np.diff(xyz, axis=0)
        lengths = np.linalg.norm(bones, axis=2)
        if not np.all((lengths > .13) & (lengths < .50)) or np.any(abs(bones[..., 2]) > .5*lengths):
            return None, "depth"
        if np.max(abs(lengths[:, 0]/lengths[:, 1]-1)) > .28:
            return None, "depth"
        return lengths.T, "steady"

    def update(self, pose, aspect, stamp):
        if self.stage == 2:
            return
        values, self.hint = self.measure(pose, aspect)
        if self.samples and stamp-self.samples[-1][0] > 250000:
            self.samples.clear()
            self.progress = 0.
        if values is None:
            return
        self.samples.append((stamp, values))
        self.progress = min(1., len(self.samples)/10, (stamp-self.samples[0][0])/900000)
        if self.progress < 1.:
            return
        batch = np.array([v for _, v in self.samples])
        median = np.median(batch, axis=0)
        self.samples.clear()
        self.progress = 0.
        if np.max(np.median(abs(batch/median-1), axis=0)) > .065:
            self.hint = "depth"
            return
        if self.stage == 0:
            self.first = median
            self.stage = 1
            self.hint = "pose"
        elif np.max(abs(median/self.first-1)) > .20:
            self.hint = "repeat"
            self.stage = 0
        else:
            self.stage = 2
            self.hint = "ready"
            self.progress = 1.
            self.lengths = dict(zip(("left", "right"), ((self.first+median)/2).tolist()))


@lru_cache(maxsize=12)
def panel(stage, hint):
    """Cache the illustration and text. Only the progress bar changes each frame."""
    from PIL import Image, ImageDraw, ImageFont
    cn = FONT.exists()
    def font(size):
        if cn:
            return ImageFont.truetype(str(FONT), size, index=2)
        return ImageFont.load_default(size=size)

    with Image.open(ART) as art:
        half = art.width//2
        i = min(stage, 1)
        figure = art.crop((i*half, 0, (i+1)*half, art.height)).convert("RGB")
        figure.thumbnail((354, 354), Image.Resampling.LANCZOS)
    card = Image.new("RGB", (400, 620), "white")
    card.paste(figure, ((400-figure.width)//2, 82))
    draw = ImageDraw.Draw(card)
    headings = [("双臂向两侧平举", "Arms out straight"), ("屈肘，前臂向上", "Forearms up"), ("校准完成", "Ready")]
    hints = {"frame": ("请让双肩、肘、腕全部入镜", "Keep both arms in view"),
             "face": ("面向相机，双肩放平", "Face camera, level shoulders"),
             "pose": ("请模仿上图动作", "Match this pose"),
             "depth": ("关节点不稳定，请调整站位", "Move for a clearer view"),
             "steady": ("动作正确，请保持", "Hold still"),
             "repeat": ("两次骨长不一致，请重试", "Mismatch, please retry"),
             "ready": ("双臂放松，按空格开始", "Relax, press SPACE to start")}
    for y, text, size, color in [
        (28, "GoRobot    /    %02d   •   02" % min(stage+1, 2), 19, "#00776f"),
        (72, headings[stage][not cn], 32, "#112945"),
        (455, hints[hint][not cn], 24, "#00776f"),
        (550, "仿真跟随已暂停" if cn else "Tracking paused", 21, "#354e62"),
        (591, "C  重新校准      S  跳过" if cn else "C  Restart       S  Skip", 20, "#354e62")]:
        draw.text((200, y), text, anchor="mm", fill=color, font=font(size))
    return cv2.cvtColor(np.asarray(card), cv2.COLOR_RGB2BGR)


def guide(image, calibration):
    h, w = image.shape[:2]
    card = panel(calibration.stage, calibration.hint).copy()
    cv2.rectangle(card, (35, 495), (365, 508), (233, 236, 232), -1)
    cv2.rectangle(card, (35, 495), (35+round(330*calibration.progress), 508), (137, 157, 0), -1)
    width = min(round(400*h/620), w//2)
    view = np.full_like(image, (33, 27, 22))
    view[:, -width:] = cv2.resize(card, (width, h), interpolation=cv2.INTER_AREA)
    vh = round((w-width)*h/w)
    view[(h-vh)//2:(h-vh)//2+vh, :w-width] = cv2.resize(image, (w-width, vh))
    return view
