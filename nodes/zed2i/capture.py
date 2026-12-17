"""Rectified ZED left image and aligned metric depth from the same grab."""
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import sys
import time

import cv2
import numpy as np


@dataclass
class Frame:
    bgr: np.ndarray
    sample_mono_us: int
    depth: np.ndarray | None = None
    intrinsics: dict | None = None
    sensor_ns: int | None = None
    confidence: np.ndarray | None = None
    guard_skipped: int = 0


class StereoFrameGuard:
    """Reject abrupt image displacement accompanied by stereo depth collapse."""

    def __init__(self, serial=None):
        self.serial = serial
        self.gray = None
        self.coverage = 0.
        self.last_us = 0
        self.skipped = 0

    def accept(self, frame):
        # Keep tiny independent samples. SDK buffers change on the next grab.
        gray = cv2.cvtColor(frame.bgr[::8, ::8], cv2.COLOR_BGR2GRAY)
        z = frame.depth[::8, ::8]
        coverage = float(np.mean(np.isfinite(z) & (z > 0)))
        if (self.gray is not None and gray.shape == self.gray.shape
                and 0 < frame.sample_mono_us - self.last_us < 200_000
                and coverage < .6 * self.coverage):
            delta = cv2.absdiff(gray, self.gray)
            changed = float(np.mean(delta > 25))
            if changed > .35 and delta.mean() > 30:
                self.skipped += 1
                if self.skipped <= 3 or self.skipped % 30 == 0:
                    print(f"ZED skipped suspect stereo frame #{self.skipped} SN={self.serial} "
                          f"(changed={changed:.0%}, depth={self.coverage:.0%}->{coverage:.0%})",
                          file=sys.stderr)
                return False
        self.gray, self.coverage, self.last_us = gray, coverage, frame.sample_mono_us
        return True


@contextmanager
def open_zed(config, svo=None):
    try:
        import pyzed.sl as sl
    except (ImportError, OSError) as exc:
        raise RuntimeError(f"无法加载 ZED SDK / pyzed ({exc})。检查驱动及 SDK，或用 --image 离线测试。") from exc
    init = sl.InitParameters()
    init.sdk_verbose = 0
    init.coordinate_units = sl.UNIT.METER
    if svo:
        init.set_from_svo_file(str(svo))
        init.svo_real_time_mode = False
    else:
        init.camera_resolution = getattr(sl.RESOLUTION, config["resolution"])
        init.camera_fps = config["fps"]
        if config.get("serial"):
            init.set_from_serial_number(int(config["serial"]))
    init.depth_mode = getattr(sl.DEPTH_MODE, config["depth_mode"])
    camera = sl.Camera()
    try:
        status = camera.open(init)
        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"ZED open failed: {status}")
        device = camera.get_camera_information()
        if not svo and config.get("serial") and device.serial_number != int(config["serial"]):
            raise RuntimeError(f"ZED serial mismatch: {device.serial_number}")
        info = device.camera_configuration
        k = info.calibration_parameters.left_cam
        intrinsics = {field: float(getattr(k, field)) for field in ("fx", "fy", "cx", "cy")}
        guard = StereoFrameGuard(device.serial_number) if not svo and config.get("frame_guard", True) else None
        yield zed_frames(sl, camera, intrinsics, config.get("depth_confidence", 90), guard)
    finally:
        camera.close()


def zed_frames(sl, camera, intrinsics, threshold=90, guard=None):
    left, depth, confidence = sl.Mat(), sl.Mat(), sl.Mat()
    runtime = sl.RuntimeParameters()
    if not 1 <= threshold <= 100:
        raise ValueError("depth_confidence must be in [1, 100]")
    runtime.confidence_threshold = int(threshold)
    corrupt = 0
    while True:
        status = camera.grab(runtime)
        received = time.monotonic_ns() // 1000
        if status == sl.ERROR_CODE.END_OF_SVOFILE_REACHED:
            return
        if guard is not None and status == sl.ERROR_CODE.CORRUPTED_FRAME and corrupt < 5:
            corrupt += 1
            print(f"ZED skipped SDK corrupted frame ({corrupt}/5)", file=sys.stderr)
            continue
        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"ZED grab failed: {status}")
        corrupt = 0
        sensor_ns = camera.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
        if camera.retrieve_image(left, sl.VIEW.LEFT) != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError("ZED left image unavailable")
        if camera.retrieve_measure(depth, sl.MEASURE.DEPTH) != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError("ZED depth unavailable")
        if camera.retrieve_measure(confidence, sl.MEASURE.CONFIDENCE) != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError("ZED confidence map unavailable")
        bgr = cv2.cvtColor(left.get_data(), cv2.COLOR_BGRA2BGR)
        z = depth.get_data()
        quality = confidence.get_data()
        if z.shape != bgr.shape[:2] or quality.shape != z.shape:
            raise RuntimeError("ZED depth and left image sizes differ")
        # The consumer finishes processing before the next grab overwrites sl.Mat.
        frame = Frame(bgr, received, z, intrinsics, sensor_ns, quality)
        if guard is not None:
            if not guard.accept(frame):
                continue
            frame.guard_skipped = guard.skipped
        yield frame


def image_frames(path, fps):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f"Cannot read {path}")
    while True:
        start = time.monotonic()
        yield Frame(bgr, time.monotonic_ns() // 1000)
        time.sleep(max(0, start + 1 / fps - time.monotonic()))


def zed_devices():
    """Find the video stream, excluding HID and the second V4L2 metadata node."""
    for entry in sorted(Path("/sys/class/video4linux").glob("video*")):
        try:
            usb = (entry / "device").resolve().parent
            if ((entry / "index").read_text(encoding="utf-8").strip() == "0" and
                    (usb / "idVendor").read_text(encoding="utf-8").strip() == "2b03" and
                    (usb / "idProduct").read_text(encoding="utf-8").strip() == "f880"):
                yield int(entry.name[5:]), int(float((usb / "speed").read_text(encoding="utf-8")))
        except FileNotFoundError:
            continue


@contextmanager
def open_uvc(device, fps):
    index, speed = device
    camera = cv2.VideoCapture(index, cv2.CAP_V4L2)
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Cannot open ZED /dev/video{index}")
        width, height = (2560, 720) if speed >= 5000 else (1344, 376)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        camera.set(cv2.CAP_PROP_FPS, fps if speed >= 5000 else 15)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        yield uvc_frames(camera)
    finally:
        camera.release()


def uvc_frames(camera):
    while True:
        ok, stereo = camera.read()
        received = time.monotonic_ns() // 1000
        if not ok:
            raise RuntimeError("ZED UVC read failed")
        h, w = stereo.shape[:2]
        if (w, h) not in {(1344, 376), (2560, 720), (3840, 1080), (4416, 1242)}:
            raise RuntimeError(f"Unexpected ZED stereo frame size {w}x{h}")
        yield Frame(stereo[:, :w//2].copy(), received)
