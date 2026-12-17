"""Offline checks for model inference, RGB/depth alignment and transport."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import zmq

from nodes.zed2i.capture import Frame, StereoFrameGuard, uvc_frames, zed_frames
from nodes.zed2i.landmarks import Landmarkers, camera_xyz, overlay


class CaptureTest(unittest.TestCase):
    def test_recover_missing_wrist_in_absolute_pixels(self):
        from types import SimpleNamespace
        frame = Frame(np.zeros((360, 640, 3), np.uint8), 1000000)
        pose = [{} for _ in range(33)]
        for j, x in enumerate((.25, .75)):
            pose[11+j] = pose[15+j] = dict(x=x, y=.5, presence=.95, visibility=.95)
        model = Mock()
        pt = lambda: SimpleNamespace(x=.5, y=.5, z=0., visibility=1., presence=1.)
        model.crop.detect.return_value = SimpleNamespace(
            hand_landmarks=[[pt() for _ in range(21)]],
            hand_world_landmarks=[[pt() for _ in range(21)]],
            handedness=[[SimpleNamespace(category_name="Left", score=.85)]])
        hands = [dict(landmarks=[pose[15]])]
        Landmarkers.recover(model, frame, frame.bgr, pose, hands)
        self.assertEqual(len(hands), 2)
        self.assertEqual(hands[1]["landmarks"][0]["x"], .75)
        self.assertTrue(hands[1]["recovered"])
        pose[16] = pose[15]
        Landmarkers.recover(model, frame, frame.bgr, pose, hands[:1])
        model.crop.detect.assert_called_once()

    def test_calibration_pauses_publication_until_space(self):
        import contextlib
        import io
        from nodes.zed2i import main
        from tests.test_reconstruction import camera

        frames = [Frame(np.zeros((18, 32, 3), np.uint8), 1000000+i*33333) for i in range(66)]
        args = Mock(config=Path("config/zed2i.yaml"), pose="full", image=None, svo=None,
                    backend="sdk", no_publish=True, show=True, calibrate=True, json=True, frames=66)
        keys = iter([32]+[-1]*62+[32, -1, -1])
        output = io.StringIO()
        with patch.object(main, "open_zed", return_value=contextlib.nullcontext(frames)), \
                patch.object(main, "Landmarkers") as models, patch.object(main, "LiveView") as view, \
                contextlib.redirect_stdout(output):
            models.return_value.__enter__.return_value.detect.side_effect = [
                (camera(i, "straight" if i < 31 else "bent")["pose"], []) for i in range(66)]
            def show(*_):
                view.return_value.key = next(keys)
                return True
            view.return_value.show.side_effect = show
            main.run(args)
        messages = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(len(messages), 66)
        self.assertTrue(all(not msg["valid"] and not msg["pose"] and not msg["hands"]
                            for msg in messages[:64]))
        self.assertNotEqual(messages[63]["session_id"], messages[64]["session_id"])
        self.assertTrue(messages[64]["valid"])
        np.testing.assert_allclose(messages[64]["arm_lengths_m"]["right"], [.30, .25])

    def test_stereo_guard(self):
        guard = StereoFrameGuard()
        image = np.zeros((80, 160, 3), np.uint8)
        image[:, :80] = 160
        depth = np.ones(image.shape[:2], np.float32)
        self.assertTrue(guard.accept(Frame(image, 1000, depth)))
        # Both SDK buffers may be reused between successive grabs.
        image[:] = np.roll(image, 56, axis=1)
        depth[:64] = np.nan
        self.assertFalse(guard.accept(Frame(image, 18000, depth)))
        self.assertFalse(guard.accept(Frame(image, 35000, depth)))
        image[:] = np.roll(image, -56, axis=1)
        depth[:] = 1.
        self.assertTrue(guard.accept(Frame(image, 51000, depth)))
        # Changes in only one signal must pass, as must local arm movement.
        image[:] = 255 - image
        self.assertTrue(guard.accept(Frame(image, 68000, depth)))
        depth[:] = np.nan
        self.assertTrue(guard.accept(Frame(image, 85000, depth)))
        depth[:] = 1.
        self.assertTrue(guard.accept(Frame(image, 102000, depth)))
        image[:, :40] = 0
        depth[:] = np.nan
        self.assertTrue(guard.accept(Frame(image, 119000, depth)))
        depth[:] = 1.
        self.assertTrue(guard.accept(Frame(image, 136000, depth)))
        image[:] = 255 - image
        depth[:] = np.nan
        self.assertTrue(guard.accept(Frame(image, 400000, depth)))

    def test_sdk_corruption_bounded_retry(self):
        sl, camera = Mock(), Mock()
        camera.grab.side_effect = [sl.ERROR_CODE.CORRUPTED_FRAME,
                                   sl.ERROR_CODE.END_OF_SVOFILE_REACHED]
        self.assertEqual(list(zed_frames(sl, camera, {}, guard=StereoFrameGuard())), [])
        camera.retrieve_image.assert_not_called()
        camera.grab.side_effect = [sl.ERROR_CODE.CORRUPTED_FRAME] * 6
        with self.assertRaisesRegex(RuntimeError, "grab failed"):
            next(zed_frames(sl, camera, {}, guard=StereoFrameGuard()))

    def test_batched_depth_matches_scalar_at_edges_and_on_bad_depth(self):
        from types import SimpleNamespace
        from nodes.zed2i.landmarks import depth_sample, depth_batch
        rng = np.random.default_rng(713)
        depth = rng.normal(1.5, .03, (50, 80)).astype("f")
        depth[:15, :20] = np.nan
        depth[::5, ::3] = np.inf
        depth[22:32] = -1.
        depth[:, 58:] = 2.4
        cost = rng.uniform(5, 90, depth.shape).astype("f")
        cost[12:22] = 99.
        cost[35:37] = np.nan
        frame = Frame(None, 1, depth, dict(cx=40, cy=25, fx=50, fy=49), confidence=cost)
        points = [SimpleNamespace(x=x, y=y) for x, y in rng.uniform(-.01, 1.01, (512, 2))]
        points.extend(SimpleNamespace(x=x, y=y) for x, y in [(0, 0), (1, .5), (.9999, .9999)])
        for confidence in (cost, None):
            frame.confidence = confidence
            for p, (xyz, q) in zip(points, depth_batch(frame, points), strict=True):
                ref, score = depth_sample(frame, p.x, p.y)
                self.assertEqual(xyz is None, ref is None)
                if ref is not None:
                    np.testing.assert_allclose(xyz, ref, atol=1e-6)
                self.assertAlmostEqual(q, score, places=6)
        frame.depth = None
        self.assertEqual(depth_batch(frame, points), [(None, 0.)]*len(points))

    def test_side_palm_result_never_reuses_an_old_frame(self):
        from concurrent.futures import Future
        with Landmarkers("lite", side_palms=True) as model:
            frame = Frame(np.zeros((64, 64, 3), np.uint8), 100000)
            old = Future()
            with patch.object(model.worker, "submit", return_value=old) as submit:
                self.assertEqual(model.detect(frame)[1], [])
                self.assertEqual(model.detect(frame)[1], [])
                submit.assert_called_once()
                old.set_result(None)
                submit.return_value = Future()
                self.assertEqual(model.detect(frame)[1], [])
                self.assertEqual(submit.call_count, 2)

    def test_depth(self):
        z = np.full((9, 10), 2, np.float32)
        z[4, 6] = np.nan
        z[4, 5] = np.inf
        frame = Frame(np.zeros((9, 10, 3), np.uint8), 10, z, dict(fx=10, fy=9, cx=5, cy=4))
        np.testing.assert_allclose(camera_xyz(frame, .6, 4 / 9), [.2, 0, 2])
        self.assertIsNone(camera_xyz(frame, 1., .5))
        z[:] = np.nan
        self.assertIsNone(camera_xyz(frame, .2, .3))

    def test_mixed_depth_edge_and_confidence(self):
        z = np.ones((5, 5), np.float32)
        frame = Frame(np.zeros((5, 5, 3), np.uint8), 10, z, dict(fx=5, fy=5, cx=2, cy=2))
        z[:, 3:] = 4.
        self.assertIsNone(camera_xyz(frame, .4, .4))
        z[:, 3] = 1.
        self.assertEqual(camera_xyz(frame, .4, .4)[2], 1.)
        frame.confidence = np.full_like(z, 99.)
        self.assertIsNone(camera_xyz(frame, .4, .4))

    def test_uvc_left(self):
        camera = Mock()
        stereo = np.zeros((376, 1344, 3), np.uint8)
        stereo[:, 672:] = 255
        camera.read.return_value = (True, stereo)
        frame = next(uvc_frames(camera))
        self.assertEqual(frame.bgr.shape, (376, 672, 3))
        self.assertFalse(frame.bgr.any())
        self.assertIsNone(camera_xyz(frame, .5, .5))

    def test_sdk_pair(self):
        sl, camera = Mock(), Mock()
        left, depth, confidence = Mock(), Mock(), Mock()
        sl.Mat.side_effect = [left, depth, confidence]
        confidence.get_data.return_value = np.array([[12.]], np.float32)
        left.get_data.return_value = np.array([[[1, 2, 3, 255]]], np.uint8)
        depth.get_data.return_value = np.array([[2.5]], np.float32)
        camera.grab.side_effect = [sl.ERROR_CODE.SUCCESS, sl.ERROR_CODE.END_OF_SVOFILE_REACHED]
        camera.retrieve_image.return_value = camera.retrieve_measure.return_value = sl.ERROR_CODE.SUCCESS
        camera.get_timestamp.return_value.get_nanoseconds.return_value = 1001
        frame, = list(zed_frames(sl, camera, {}))
        self.assertEqual(frame.bgr.tolist(), [[[1, 2, 3]]])
        self.assertEqual(frame.depth.item(), 2.5)
        self.assertEqual(frame.confidence.item(), 12.)
        self.assertEqual(frame.sensor_ns, 1001)

    def test_models(self):
        frame = Frame(np.zeros((256, 256, 3), np.uint8), 100)
        for variant in ("lite", "full", "heavy"):
            with self.subTest(variant=variant), Landmarkers(variant) as models:
                pose, hands = models.detect(frame)
                self.assertEqual((pose, hands), ([], []))
                self.assertEqual(overlay(frame.bgr, pose, hands).shape, frame.bgr.shape)

    def test_wire(self):
        with tempfile.TemporaryDirectory() as directory, zmq.Context() as context:
            path = Path(directory) / "blank.png"
            cv2.imwrite(str(path), np.zeros((200, 200, 3), np.uint8))
            with context.socket(zmq.SUB) as sub:
                sub.subscribe(b"camera.skeleton")
                port = sub.bind_to_random_port("tcp://127.0.0.1")
                cmd = [sys.executable, "-m", "nodes.zed2i.main", "--image", str(path),
                       "--frames", "40", "--no-preview", "--pub-endpoint", f"tcp://127.0.0.1:{port}"]
                with subprocess.Popen(cmd) as node:
                    try:
                        self.assertTrue(sub.poll(10000))
                        topic, payload = sub.recv_multipart()
                        msg = json.loads(payload)
                        self.assertEqual(topic, b"camera.skeleton")
                        self.assertEqual(msg["status"], "SEARCHING")
                        self.assertFalse(msg["valid"])
                        self.assertEqual(msg["source"], "image")
                        self.assertIsNone(msg["intrinsics"])
                        self.assertEqual(node.wait(timeout=15), 0)
                    finally:
                        if node.poll() is None:
                            node.terminate()
