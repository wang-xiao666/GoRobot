import unittest
from dataclasses import replace

import numpy as np

from nodes.bimanual.rig import Robot
from nodes.eyes.actor import Actor, Imitation
from nodes.eyes.camera import Cameras
from nodes.eyes.controls import intervention
from nodes.eyes.evaluate import scenes
from nodes.eyes.run import trial
from nodes.eyes.vision import measure


class VisionControl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = Robot(optical=True)
        cls.cam = Cameras(cls.robot)
        cls.addClassCleanup(cls.cam.close)
        cls.model = Imitation()
        cls.shaft, cls.thread = scenes("dev", 1)

    def run_scene(self, scene, **kw):
        return trial(self.robot, self.cam, scene, self.model, **kw)

    def test_decision_from_same_placement(self):
        self.assertEqual(replace(self.shaft, task="thread"), self.thread)
        for s in (self.shaft, self.thread):
            row = self.run_scene(s)
            self.assertTrue(row["success"], row)
            self.assertEqual(row["selected"], s.task)
            if s.task == "shaft":
                self.assertAlmostEqual(row["diameter_mm"], s.diameter, delta=0.15)
            else:
                self.assertAlmostEqual(row["pitch_mm"], s.pitch, delta=0.02)
                self.assertAlmostEqual(row["visual_turns"], row["turns"], delta=0.01)

    def test_hiding_thread_changes_action_despite_same_physics(self):
        # Keep the true case and all markers. Only remove the visible helix.
        def hide(pair, n):
            return self.cam.capture(self.thread, detail=False) if n == 0 else pair

        row = self.run_scene(self.thread, filter_frame=hide)
        self.assertEqual(row["selected"], "shaft")
        self.assertFalse(row["success"])

    def test_shifted_pixels_shift_both_hands(self):
        frames = []

        def capture(pair, n):
            if n == 0:
                frames.extend(pair)
            return intervention("blank")(pair, n)

        self.run_scene(self.shaft, filter_frame=capture)
        shifted = [np.roll(frame, 4, axis=1) for frame in frames]
        a, b = [
            next(Actor(self.model).actions(lambda pair=pair: pair))
            for pair in (frames, shifted)
        ]
        np.testing.assert_allclose(b.xyz - a.xyz, [[0, 1, 0]] * 2, atol=0.01)

    def test_no_blind_start_or_continuation(self):
        for mode in ("blank", "shutter", "freeze"):
            row = self.run_scene(self.thread, filter_frame=intervention(mode))
            self.assertFalse(row["success"], mode)
            self.assertEqual(row["selected"], None if mode == "blank" else "thread")
            self.assertEqual(
                row["reason"],
                "visual tracking lost" if mode == "freeze" else "missing collars",
            )

    def test_reject_malformed_pair(self):
        with self.assertRaisesRegex(ValueError, "invalid stereo pair"):
            measure([np.zeros((100, 100, 3), dtype=np.uint8)])
