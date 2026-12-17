"""Geometry, calibration and fallback checks. Does not open a real camera."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from nodes.multiview import charuco, samples as checkpoints
from nodes.multiview.calibrate import (AutoCapture, StablePair, detector, duplicate, guide,
                                        locate, select_target, window_closed)
from nodes.multiview.fusion import detect_pairs, fuse
from nodes.multiview.geometry import Rig, board, load, matrix, save, solve
from nodes.multiview.stream import closest, settings
from nodes.zed2i.capture import Frame


class MultiViewTests(unittest.TestCase):
    def setUp(self):
        self.size = (1280, 720)
        self.ka = matrix(dict(fx=520, fy=520, cx=643, cy=360))
        self.kb = matrix(dict(fx=528, fy=528, cx=646, cy=355))
        R = cv2.Rodrigues(np.array([.07, -.91, .03]))[0]
        self.rig = Rig(R, np.array([0., 0., 1.3])-R @ [0., 0., 1.15])

    def project(self, points):
        uv = []
        for p in self.rig.projections(self.ka, self.kb):
            q = points @ p[:, :3].T + p[:, 3]
            uv.append(q[:, :2]/q[:, 2:])
        return np.array(uv)

    def samples(self, tilt=.42):
        pairs = []
        rng = np.random.default_rng(321)
        for i in range(20):
            xyz = board(.12) @ cv2.Rodrigues(np.array([.2*np.cos(i), tilt, .1*i]))[0].T
            xyz += [.26*np.cos(i), .18*np.sin(i), 1.3+.16*np.sin(.7*i)]
            pairs.append(self.project(xyz)+rng.normal(0., .12, (2, 4, 2)))
        return pairs

    def test_recover_rig_and_bind_cameras(self):
        samples = self.samples()
        samples[3][1] += [23., 9.]
        rig, metrics = solve(samples, self.ka, self.kb, self.size, .12)
        self.assertEqual(metrics["rejected"], 1)
        self.assertLess(np.linalg.norm(rig.t-self.rig.t), .01)
        err = cv2.Rodrigues(rig.R.T @ self.rig.R)[0]
        self.assertLess(np.linalg.norm(err), np.radians(.5))
        self.assertLess(metrics["rms_px"], 1.)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = dict(settings(), extrinsics=Path(tmp)/"rig.yaml")
            save(cfg, rig, self.size, .12, metrics, self.ka, self.kb)
            recovered, _ = load(cfg, self.size, self.ka, self.kb)
            np.testing.assert_allclose(recovered.R, rig.R)
            with self.assertRaises(ValueError):
                load(cfg, (640, 360), self.ka, self.kb)
            with self.assertRaises(ValueError):
                load(dict(cfg, side_serial=22), self.size, self.ka, self.kb)
            with self.assertRaises(ValueError):
                load(cfg, self.size, self.ka*1.1, self.kb)

    def test_reject_poor_data(self):
        samples = self.samples()
        for bad in [samples[:12], [samples[0]]*18]:
            with self.assertRaises(ValueError):
                solve(bad, self.ka, self.kb, self.size, .12)
        samples[-1][1] += [10., 40.]
        with self.assertRaises(ValueError):
            solve(samples, self.ka, self.kb, self.size, .12)

    def test_target_and_stability(self):
        codes = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        img = np.full((300, 500), 255, np.uint8)
        reader = detector()
        img[30:270, 130:370] = cv2.aruco.generateImageMarker(codes, 1, 240)
        self.assertIsNone(locate(reader, img))
        img[30:270, 130:370] = cv2.aruco.generateImageMarker(codes, 0, 240)
        p = locate(reader, img)
        self.assertAlmostEqual(np.linalg.norm(p[0]-p[1]), 240, delta=1)
        collector = StablePair()
        for i in range(6):
            result = collector.update([p, p+1], i*33000)
        self.assertTrue(duplicate(result+1, [result]))
        self.assertFalse(duplicate(result+45, [result]))
        self.assertIsNone(collector.update([p+10, p], 200000))
        self.assertIsNone(collector.update([None, p], 230000))

    @unittest.skipUnless(shutil.which("pdftoppm"), "poppler required for PDF rasterization")
    def test_projected_pdf(self):
        data = subprocess.check_output(["pdftoppm", "-r", "254", "-singlefile", "-png",
                                        "docs/Apriltag120id0.pdf"])
        paper = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        reader = detector()
        src = locate(reader, paper)
        np.testing.assert_allclose(np.linalg.norm(src-np.roll(src, 1, axis=0), axis=1)/10,
                                   120, atol=.2)
        pairs = []
        for points in self.samples(-.45):
            pair = []
            for uv in points:
                h = cv2.getPerspectiveTransform(src, np.float32(uv))
                image = cv2.warpPerspective(paper, h, self.size, borderValue=255)
                p = locate(reader, image)
                if p is not None:
                    pair.append(p)
            if len(pair) == 2:
                pairs.append(pair)
        rig, metrics = solve(pairs, self.ka, self.kb, self.size, .12)
        self.assertLess(np.linalg.norm(rig.t-self.rig.t), .03)
        self.assertLess(metrics["rms_px"], 1.)

    def test_charuco_partial_stability(self):
        detector = StablePair()
        view = self.project((charuco.GRID-.5)*.27+[0, 0, 1.4])
        for i in range(6):
            pair = view.copy()
            pair[0, :3] = np.nan
            pair[1, 12:] = np.nan
            pair[i % 2, 5+i % 3] = np.nan
            stable = detector.update(pair, i*33000)
        self.assertIsNotNone(stable)
        self.assertEqual(charuco.common(stable).sum(), 8)
        self.assertTrue(duplicate(stable, [view]))
        self.assertFalse(duplicate(stable+30, [view]))
        self.assertIsNone(detector.update(view+8, 198000))
        self.assertFalse(charuco.enough(np.arange(16) < 8))
        self.assertFalse(charuco.enough(np.arange(16) % 4 < 2))

    @unittest.skipUnless(shutil.which("pdftoppm"), "poppler required for PDF rasterization")
    def test_charuco_pdfs_and_calibration(self):
        reader = charuco.detector()
        papers = [("docs/calib.io_charuco_200x150_5x5_15_11_DICT_4X4(1).pdf", 75),
                  ("docs/charuco-A4-180mm.pdf", 180), ("docs/charuco-A3-270mm.pdf", 270)]
        for filename, width in papers:
            data = subprocess.check_output(["pdftoppm", "-r", "127", "-singlefile", "-png", filename])
            paper = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
            points = charuco.locate(reader, paper)
            expected = (charuco.GRID[:, :2]-.5)*width*5
            np.testing.assert_allclose(points-points.mean(axis=0), expected, atol=1.)
        # Reproject the actual enlarged print into both rectified views.
        src = points[[0, 3, 15, 12]]
        pairs = []
        for i in range(30):
            r = cv2.Rodrigues(np.array([.2*np.cos(i), -.45+.1*np.sin(i), .15*np.cos(.6*i)]))[0]
            xyz = board(.27*.6) @ r.T
            xyz += [.26*np.cos(i), .18*np.sin(i), 1.3+.16*np.sin(.7*i)]
            pair = []
            for uv in self.project(xyz):
                h = cv2.getPerspectiveTransform(src, np.float32(uv))
                image = cv2.warpPerspective(paper, h, self.size, borderValue=255)
                p = charuco.locate(reader, cv2.GaussianBlur(image, (5, 5), .85))
                if p is not None:
                    p[(i+len(pair)) % 16] = np.nan
                    pair.append(p)
            if len(pair) == 2 and charuco.enough(charuco.common(pair)):
                pairs.append(np.array(pair))
        self.assertGreaterEqual(len(pairs), 16)
        pairs[3][1] += [20, 30]
        rig, metrics = solve(pairs, self.ka, self.kb, self.size, .27, is_charuco=True)
        self.assertEqual(metrics["rejected"], 1)
        self.assertLess(np.linalg.norm(rig.t-self.rig.t), .01)
        self.assertLess(np.linalg.norm(cv2.Rodrigues(rig.R.T @ self.rig.R)[0]), np.radians(.5))
        with tempfile.TemporaryDirectory() as tmp:
            cfg = dict(settings(), extrinsics=Path(tmp)/"rig.yaml")
            save(cfg, rig, self.size, .27, metrics, self.ka, self.kb, is_charuco=True)
            _, data = load(cfg, self.size, self.ka, self.kb)
            self.assertAlmostEqual(data["marker_m"], .0396)
            args = Mock(board_mm=None, tag_mm=None)
            self.assertEqual(select_target(args), (True, .075))
            self.assertEqual(select_target(args, board_mm=100), (True, .1))
            self.assertEqual(select_target(args, data, board_mm=100), (True, .27))
            self.assertEqual(select_target(Mock(board_mm=99.5, tag_mm=None), board_mm=100), (True, .0995))
            self.assertEqual(select_target(args, data), (True, .27))
            self.assertEqual(select_target(args, {"tag_m": .12}), (False, .12))
            args.tag_mm = 120.
            self.assertEqual(select_target(args, data), (False, .12))
        pairs[-1][1] += [20, 30]
        with self.assertRaises(ValueError):
            solve(pairs, self.ka, self.kb, self.size, .27, is_charuco=True)

    def test_charuco_jitter_and_stable_ids(self):
        base = self.project((charuco.GRID-.5)*.27+[0, 0, 1.4])
        tracker = StablePair()
        for i in range(6):
            pair = base.copy()
            if i == 3:
                pair[0, 8] += 9
            sample = tracker.update(pair, i*33000)
        self.assertEqual(charuco.common(sample).sum(), 15)
        self.assertTrue(np.isnan(sample[:, 8]).all())
        self.assertIsNone(tracker.update(base+10, 198000))
        self.assertIsNone(tracker.update(base, 500000))

    def test_auto_capture_requires_sustained_stability(self):
        base = self.project((charuco.GRID-.5)*.27+[0, 0, 1.4])
        hold = AutoCapture(True)
        for i in range(10):
            pair = None if i == 4 else base+(-1)**i*.75
            self.assertFalse(hold.update(pair, i*33333))
        self.assertTrue(hold.update(base, 333330))
        self.assertFalse(hold.update(None, 500000))
        self.assertEqual(hold.progress, 0.)
        # Each step is small, but continuous motion must never finish a hold.
        for i in range(25):
            self.assertFalse(hold.update(base+i*.9, 600000+i*33333))
        hold.reset()
        rotated = base.copy()
        rotated[1] = rotated[1, ::-1]
        hold.update(base, 0)
        self.assertFalse(hold.aligned(rotated))
        self.assertFalse(hold.update(base, 180000))
        self.assertEqual(hold.progress, 0.)

    def test_coverage_guidance_uses_only_training_samples(self):
        samples = self.samples(-.45)
        self.assertIn("ENTER", guide(samples, self.size, False, False))
        for pair in samples[:-3]:
            pair[1, :, 1] -= pair[1, :, 1].mean()
        # The most recent three positions cover B vertically, but are held out.
        self.assertIn("validation positions needed: 1", guide(samples, self.size, False, False))
        self.assertIn("up / down (camera B)", guide(samples[:-3], self.size, False, False))
        with self.assertRaisesRegex(ValueError, "采样范围.*B 上下"):
            solve(samples, self.ka, self.kb, self.size, .12)
        self.assertIn("verify", guide(samples[-3:], self.size, False, True))

    def test_recover_samples_and_solve_offline(self):
        from nodes.multiview.calibrate import run
        from nodes.multiview.geometry import check_cameras
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"capture.npz"
            cfg = dict(settings(), extrinsics=Path(tmp)/"rig.yaml")
            pairs = self.samples()
            checkpoints.write(path, cfg, pairs, self.size, self.ka, self.kb, .12, False)
            data, restored, size, charuco_mode, width = checkpoints.read(path, cfg)
            self.assertEqual((size, charuco_mode, width), (self.size, False, .12))
            np.testing.assert_allclose(restored, pairs, atol=.0001)
            with self.assertRaises(ValueError):
                checkpoints.read(path, dict(cfg, side_serial=123))
            with self.assertRaises(ValueError):
                check_cameras(data, cfg, size, self.ka*1.2, self.kb)
            args = Mock(mode="solve", resume=path, board_mm=None, tag_mm=None)
            with patch("nodes.multiview.calibrate.settings", return_value=cfg), \
                    patch("nodes.multiview.calibrate.paired") as cameras:
                run(args)
                cameras.assert_not_called()
                before = cfg["extrinsics"].read_bytes()
                recovered, _ = load(cfg, size, self.ka, self.kb)
                self.assertLess(np.linalg.norm(recovered.t-self.rig.t), .01)
                checkpoints.write(path, cfg, pairs[:10], size, self.ka, self.kb, .12, False)
                with self.assertRaisesRegex(ValueError, "15"):
                    run(args)
                self.assertEqual(before, cfg["extrinsics"].read_bytes())

    def test_recover_partial_charuco_and_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"capture.npz"
            cfg = settings()
            points = self.project((charuco.GRID-.5)*.1+[0, 0, 1.4])
            points[:, 1:4] = np.nan
            checkpoints.write(path, cfg, [points], self.size, self.ka, self.kb, .1, True)
            _, restored, _, charuco_mode, width = checkpoints.read(path, cfg)
            self.assertTrue(charuco_mode)
            self.assertEqual(width, .1)
            np.testing.assert_allclose(restored[0], points, equal_nan=True, atol=.0001)
            checkpoints.write(path, cfg, [], self.size, self.ka, self.kb, .1, True)
            with self.assertRaisesRegex(ValueError, "缺少"):
                checkpoints.read(path, cfg)

    def test_window_manager_close(self):
        with patch.object(cv2, "getWindowProperty", side_effect=cv2.error("NULL guiReceiver")):
            self.assertTrue(window_closed("test"))
        with patch.object(cv2, "getWindowProperty", side_effect=cv2.error("other error")):
            with self.assertRaises(cv2.error):
                window_closed("test")

    def test_zoomed_patch_keeps_sensor_coordinates(self):
        reader = Mock()
        code = np.array([0])
        seed = np.array([[[295, 195], [305, 195], [305, 205], [295, 205]]])
        uv = np.array([[150., 70.], [170., 75.]])
        zoomed = ((uv+.5)*2-.5).reshape(-1, 1, 2)
        reader.detectBoard.side_effect = [(None, None, [seed], code),
                                          (zoomed, np.array([[0], [5]]), [], None)]
        dense = charuco.locate(reader, np.zeros((480, 640), np.uint8))
        np.testing.assert_allclose(dense[[0, 5]], uv+[140, 40])
        self.assertEqual(np.isfinite(dense[:, 0]).sum(), 2)

    def test_clock(self):
        f = lambda t: Frame(None, 1, sensor_ns=t*1000000)
        a, b, c = f(200), f(176), f(210)
        self.assertIs(closest(a, [b, c], 18000000), c)
        self.assertIsNone(closest(a, [b], 18000000))

    def poses(self):
        xyz = np.array([[.18, -.1, 1.3], [-.18, -.1, 1.3],
                        [.25, .17, 1.27], [-.25, .17, 1.27],
                        [.2, .12, 1.04], [-.2, .12, 1.04]])
        views = []
        for i, pixels in enumerate(self.project(xyz)):
            points = [{} for _ in range(33)]
            for j, (uv, point) in enumerate(zip(pixels, xyz)):
                p = point if not i else self.rig.R.T @ (point-self.rig.t)
                x, y = uv/self.size
                points[j+11] = dict(x=x, y=y, camera_m=p.tolist(), model_m=(point-xyz[0]).tolist(),
                                    presence=1., visibility=1., depth_quality=.9)
            views.append(points)
        return views

    def test_depth_conflict_occlusion_and_triangulation(self):
        a, b = self.poses()
        a[11]["camera_m"] = a[15]["camera_m"]
        a[15]["visibility"] = .05
        a[16]["camera_m"] = b[16]["camera_m"] = None
        pose, sources = fuse(self.rig, self.ka, self.kb, self.size, a, b)
        self.assertEqual(sources["11"], "MULTI")
        np.testing.assert_allclose(pose[11]["camera_m"], [.18, -.1, 1.3])
        self.assertEqual(sources["15"], "SIDE")
        self.assertIsNone(pose[15]["model_m"])
        self.assertEqual(sources["16"], "TRIANGULATED")
        np.testing.assert_allclose(pose[16]["camera_m"], [-.2, .12, 1.04])
        self.assertEqual(a[15]["visibility"], .05)

    def test_palm_triangulation_depth_and_identity_guards(self):
        from nodes.multiview.palms import PALM, fuse_palms
        xyz = np.array([[.12, .1, 1.3], [.15, .025, 1.3], [.13, .018, 1.3],
                        [.11, .022, 1.3], [.09, .032, 1.3]])
        views = []
        for i, pixels in enumerate(self.project(xyz)):
            points = []
            for uv, p in zip(pixels, xyz):
                x, y = uv/self.size
                z = p if i == 0 else self.rig.R.T @ (p-self.rig.t)
                points.append(dict(x=x, y=y, camera_m=z.tolist(), depth_quality=.9, model_m=[1, 2, 3]))
            views.append(points)
        front, side = views
        hand = dict(landmarks=[{} for _ in range(21)], mp_label="Right")
        front[0].update(camera_m=None, depth_quality=0.)
        for i, p in zip(PALM, front):
            hand["landmarks"][i] = p

        def fuse(hands, sides):
            return fuse_palms(self.rig, self.ka, self.kb, self.size, hands, sides)

        result, indices = fuse([hand], [side])
        self.assertEqual(indices, [0])
        for k, x in zip(PALM, xyz):
            point = result[0]["landmarks"][k]
            np.testing.assert_allclose(point["camera_m"], x, atol=1e-6)
            self.assertEqual(point["model_m"], [1, 2, 3])
        self.assertIsNone(front[0]["camera_m"])
        self.assertEqual(fuse([hand], [side, side])[1], [])
        self.assertEqual(fuse([hand, hand], [side])[1], [])
        self.assertEqual(fuse([hand], [side[::-1]])[1], [])
        side[0]["camera_m"] = [0., 0., 3.]
        unchanged, indices = fuse([hand], [side])
        self.assertIs(unchanged[0], hand)
        self.assertFalse(indices)

    def test_dual_stream_keeps_hands_and_uses_real_times(self):
        a, b = self.poses()
        front, side = Mock(), Mock()
        front.detect.return_value = a, ["front_hand"]
        side.detect.return_value = b, []
        def frame(k, t):
            intrinsics = dict(fx=k[0, 0], fy=k[1, 1], cx=k[0, 2], cy=k[1, 2])
            return Frame(np.empty((720, 1280, 3), np.uint8), t, intrinsics=intrinsics, sensor_ns=t*1000)
        stream = [(frame(self.ka, 30000), frame(self.kb, 20000)), (frame(self.ka, 63333), None)]
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as pool:
            cfg = dict(settings(), extrinsics=Path(tmp)/"rig.yaml")
            save(cfg, self.rig, self.size, .12, {}, self.ka, self.kb)
            dual, single = detect_pairs(stream, cfg, front, side, pool)
        self.assertEqual(dual[0].sample_mono_us, 20000)
        self.assertEqual(dual[2], ["front_hand"])
        self.assertEqual(dual[3]["status"], "FUSED")
        self.assertEqual(single[3]["status"], "FRONT_ONLY")
        self.assertEqual(single[0].sample_mono_us, 63333)
        self.assertIs(single[1], a)
        side.detect.assert_called_once()

    def test_inconsistent_views_leave_front_untouched(self):
        a, b = self.poses()
        for idx in (11, 12):
            b[idx]["y"] += .25
        pose, sources = fuse(self.rig, self.ka, self.kb, self.size, a, b)
        self.assertIs(pose, a)
        self.assertFalse(sources)
