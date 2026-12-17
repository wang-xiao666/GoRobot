"""Two independently grabbed ZEDs, paired on IMAGE timestamps, never arrival order."""
from collections import deque
from contextlib import contextmanager, ExitStack
from dataclasses import replace
from pathlib import Path
import sys
from threading import Condition, Thread
import time

import yaml

from nodes.zed2i.capture import open_zed

DEFAULT = Path(__file__).resolve().parents[2] / "config/dual_zed.yaml"


def settings(path=DEFAULT):
    cfg = yaml.safe_load(path.read_text())
    serials = [cfg[key] for key in ("front_serial", "side_serial")]
    if any(type(n) is not int or n <= 0 for n in serials) or serials[0] == serials[1]:
        raise ValueError("请设置两个不同的相机序列号")
    if not 0 < cfg["max_skew_ms"] <= 25:
        raise ValueError("max_skew_ms must be in (0, 25]")
    cfg["extrinsics"] = (path.parent / cfg["extrinsics"]).resolve()
    return cfg


def closest(a, candidates, max_ns):
    if not candidates or not a.sensor_ns:
        return None
    b = min(candidates, key=lambda f: abs(f.sensor_ns-a.sensor_ns))
    return b if abs(a.sensor_ns-b.sensor_ns) <= max_ns else None


class PairStream:
    def __init__(self, cfg):
        self.limit = round(cfg["max_skew_ms"]*1e6)
        self.half_period = min(self.limit, round(5e8/cfg["fps"]))
        self.ready = Condition()
        self.queues = [deque(maxlen=4), deque(maxlen=4)]
        self.errors = [None, None]
        self.running = True

    def grab(self, idx, source):
        previous = 0
        try:
            for f in source:
                if not self.running:
                    return
                if not f.sensor_ns or f.sensor_ns <= previous:
                    continue
                previous = f.sensor_ns
                # ZED SDK depth and confidence storage is reused on grab().
                owned = replace(f, depth=f.depth.copy(), confidence=f.confidence.copy())
                with self.ready:
                    self.queues[idx].append(owned)
                    self.ready.notify_all()
            raise RuntimeError("camera stopped")
        except Exception as exc:
            with self.ready:
                self.errors[idx] = exc
                self.ready.notify_all()
            print(f"ZED {'AB'[idx]}: {exc}", file=sys.stderr)

    def __iter__(self):
        front, side = self.queues
        while self.running:
            with self.ready:
                self.ready.wait_for(lambda: front or self.errors[0], timeout=2.)
                if self.errors[0] or not front:
                    raise RuntimeError(f"正面相机无数据: {self.errors[0] or 'timeout'}")
                a = front[-1]
                front.clear()
                # Stop early if the previous sample is within half a period.
                deadline = time.monotonic()+self.limit/1e9
                while not self.errors[1] and (not side or side[-1].sensor_ns < a.sensor_ns):
                    if side and a.sensor_ns-side[-1].sensor_ns < self.half_period:
                        break
                    left = deadline-time.monotonic()
                    if left <= 0:
                        break
                    self.ready.wait(left)
                b = None if self.errors[1] else closest(a, side, self.limit)
                if b is not None:
                    while side and side[0].sensor_ns <= b.sensor_ns:
                        side.popleft()
            yield a, b


@contextmanager
def paired(cfg, require_both=True):
    stream = PairStream(cfg)
    with ExitStack() as stack:
        sources = []
        for role in ("front", "side"):
            try:
                sources.append(stack.enter_context(open_zed(dict(cfg, serial=cfg[role+"_serial"]))))
            except RuntimeError as exc:
                if role == "front" or require_both:
                    raise
                stream.errors[1] = exc
                print(f"侧相机不可用，仅使用正面相机: {exc}", file=sys.stderr)
        workers = [Thread(target=stream.grab, args=(i, src), daemon=True)
                   for i, src in enumerate(sources)]
        try:
            for worker in workers:
                worker.start()
            yield stream
        finally:
            stream.running = False
            for worker in workers:
                worker.join()
