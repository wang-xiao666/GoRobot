"""Record only the two application framebuffers, using the host monotonic clock."""
from collections import deque
import json
import os
from pathlib import Path
import signal
import sys
import time

import av
import cv2
import numpy as np
import zmq

FPS = 30
WIDTH, HEIGHT = 960, 720
VIEWS = ("operator", "sim")


def now_us():
    return time.monotonic_ns() // 1000


def panel(header, pixels):
    w, h = header["w"], header["h"]
    source = np.frombuffer(pixels, np.uint8).reshape(h, w, -1)
    if header["view"] == "sim":
        source = cv2.flip(cv2.cvtColor(source, cv2.COLOR_BGRA2BGR), 0)
    scale = min(WIDTH/w, HEIGHT/h)
    w, h = max(1, round(w*scale)), max(1, round(h*scale))
    x, y = (WIDTH-w)//2, (HEIGHT-h)//2
    out = np.full((HEIGHT, WIDTH, 3), 20, np.uint8)
    cv2.resize(source, (w, h), dst=out[y:y+h, x:x+w])
    return out


class Pair:
    def __init__(self):
        self.pending = {name: deque(maxlen=6) for name in VIEWS}
        self.latest = {}
        self.canvas = np.full((HEIGHT+40, WIDTH*2, 3), 20, np.uint8)

    def add(self, header, pixels):
        self.pending[header["view"]].append((header, pixels))

    def sample(self, us, tick):
        info = dict(t_ms=round(tick*1000/FPS, 3), mono_us=us)
        self.canvas[HEIGHT:] = 20
        for i, name in enumerate(VIEWS):
            x = i*WIDTH
            queue = self.pending[name]
            selected = None
            while queue and queue[0][0]["us"] <= us:
                selected = queue.popleft()
            if selected:
                header, pixels = selected
                self.canvas[:HEIGHT, x:x+WIDTH] = panel(header, pixels)
                self.latest[name] = header
            item = info[name] = self.latest.get(name)
            age = (us-item["us"])//1000 if item else None
            text = "waiting" if age is None else f"age {age} ms"
            color = (65, 155, 255) if age is None or age > 150 else (230, 230, 230)
            cv2.putText(self.canvas, f"{tick/FPS:8.3f} s     {name.upper()}    {text}",
                        (x+15, HEIGHT+27), cv2.FONT_HERSHEY_SIMPLEX, .65, color, 1, cv2.LINE_AA)
        return self.canvas, info


def record(folder, endpoint):
    stop_us = None

    def stop(*_):
        nonlocal stop_us
        if stop_us is None:
            stop_us = now_us()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # launcher requests a flush on SIGTERM
    cv2.setNumThreads(1)
    pair = Pair()
    start, tick = None, 0
    # One-second fragments keep completed portions playable after an abrupt exit.
    opts = {"movflags": "frag_keyframe+empty_moov+default_base_moof"}
    with zmq.Context() as ctx, ctx.socket(zmq.PULL) as sink, \
            av.open(str(folder/"paired.mp4"), "w", options=opts) as video, \
            (folder/"frames.jsonl").open("x") as log:
        sink.rcvhwm = 3
        sink.bind(endpoint)
        stream = video.add_stream("libx264", rate=FPS)
        stream.width, stream.height = WIDTH*2, HEIGHT+40
        stream.pix_fmt = "yuv420p"
        stream.gop_size = FPS
        stream.thread_count = 4
        stream.options = {"preset": "veryfast", "crf": "20", "tune": "zerolatency"}
        video.start_encoding()
        (folder/"ready").touch()
        while True:
            # Leave time for IPC delivery, then sample both windows at the same instant.
            if sink.poll(0 if stop_us is not None else 8):
                parts = sink.recv_multipart(copy=False)
                header = json.loads(parts[0].bytes)
                if header["view"] == "end":
                    stop_us = min(stop_us or header["us"], header["us"])
                else:
                    pair.add(header, parts[1])
                    if start is None:
                        start = header["us"]
            if start is None:
                if stop_us is not None:
                    break
                continue
            limit = stop_us if stop_us is not None else now_us() - 50000
            stamp = start + tick*1000000//FPS
            if stamp > limit:
                if stop_us is not None:
                    break
                continue
            # Bound catch-up after a stalled encoder or machine suspend.
            if limit - stamp > 150000:
                tick = (limit-start)*FPS//1000000
                stamp = start + tick*1000000//FPS
            image, info = pair.sample(stamp, tick)
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts = tick
            for packet in stream.encode(frame):
                video.mux(packet)
            log.write(json.dumps(info, separators=(",", ":")) + "\n")
            tick += 1
            if tick % FPS == 0:
                log.flush()
        for packet in stream.encode():
            video.mux(packet)
    missing = set(VIEWS) - pair.latest.keys()
    if missing:
        print(f"录像缺少窗口 {sorted(missing)}，请检查启动日志及仿真构建。", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(record(Path(sys.argv[1]), os.environ["GOROBOT_RECORDER"]))
