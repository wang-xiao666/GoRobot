"""Window capture and paired timeline without a display or physical camera."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

import av
import numpy as np
import zmq

from nodes.recording import HEIGHT, WIDTH, Pair, now_us


class RecordingTest(unittest.TestCase):
    def test_monotonic_pairing_and_gl_origin(self):
        pair = Pair()
        camera = np.full((9, 16, 3), 75, np.uint8)
        sim = np.zeros((12, 16, 4), np.uint8)
        sim[:6] = [8, 31, 120, 255]
        pair.add(dict(view="operator", us=15, w=16, h=9), camera)
        pair.add(dict(view="sim", us=12, w=16, h=12), sim)
        pair.add(dict(view="sim", us=30, w=16, h=12), 255-sim)
        image, first = pair.sample(14, 0)
        self.assertIsNone(first["operator"])
        self.assertEqual(first["sim"]["us"], 12)
        np.testing.assert_array_equal(image[HEIGHT-2, WIDTH+20], [8, 31, 120])
        image, second = pair.sample(30, 1)
        self.assertEqual(second["operator"]["us"], 15)
        np.testing.assert_array_equal(image[HEIGHT//2, 10], [75, 75, 75])
        np.testing.assert_array_equal(image[HEIGHT-2, WIDTH+20], [247, 224, 135])

    def test_flush_short_recording(self):
        with tempfile.TemporaryDirectory() as tmp, zmq.Context() as ctx, ctx.socket(zmq.PUSH) as src:
            endpoint = "ipc://" + tmp + "/frames"
            src.linger = 0
            src.immediate = 1
            src.connect(endpoint)
            proc = subprocess.Popen([sys.executable, "-m", "nodes.recording", tmp],
                                    env=dict(os.environ, GOROBOT_RECORDER=endpoint))
            try:
                self.assertTrue(src.poll(6000, zmq.POLLOUT))
                for _ in range(5):
                    for name, channels in (("operator", 3), ("sim", 4)):
                        header = dict(view=name, us=now_us(), w=16, h=12)
                        src.send_multipart([json.dumps(header).encode(), bytes(16*12*channels)])
                    time.sleep(.04)
                src.send_json(dict(view="end", us=now_us()))
                self.assertEqual(proc.wait(timeout=8), 0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            frames = [json.loads(line) for line in (Path(tmp)/"frames.jsonl").read_text().splitlines()]
            self.assertTrue(frames[-1]["operator"] and frames[-1]["sim"])
            with av.open(str(Path(tmp)/"paired.mp4")) as movie:
                times = [f.time*1000 for f in movie.decode(video=0)]
            np.testing.assert_allclose(times, [item["t_ms"] for item in frames], atol=.001)
