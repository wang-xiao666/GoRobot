import hashlib
import json
import unittest
from dataclasses import asdict, replace

import cv2
import numpy as np

from nodes.bimanual.demonstrations import ROOT, WEIGHTS, clip
from nodes.bimanual.policy import Sensing, infer
from nodes.bimanual.recurrence import GATE
from nodes.bimanual.rig import Robot
from nodes.bimanual.task import plan
from nodes.bimanual.verification import jobs, run_trial


class VideoPolicyTest(unittest.TestCase):
    def test_recorded_model(self):
        meta = json.loads(WEIGHTS.with_suffix(".json").read_text())
        self.assertEqual(
            meta["weights_sha256"], hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
        )
        self.assertEqual(meta["kit_train"], list(range(8)))
        with np.load(WEIGHTS) as w:
            np.testing.assert_allclose(w["swing"], np.median(meta["strokes"]))
            np.testing.assert_allclose(w["field"], meta["field"])

    def test_no_action_default_for_empty_or_still_input(self):
        frame = np.zeros((96, 160, 3), np.uint8)
        for n in [1, 60]:
            with self.assertRaises(ValueError):
                infer([frame] * n)

    def test_gate_recorded(self):
        audit = json.loads(GATE.with_suffix(".json").read_text())
        self.assertEqual(
            audit["weights_sha256"], hashlib.sha256(GATE.read_bytes()).hexdigest()
        )

    def test_pair_balance(self):
        scenes = list(jobs(840))
        self.assertEqual(len(scenes), 1680)
        for (a, _), (b, _) in zip(scenes[::2], scenes[1::2]):
            self.assertEqual(asdict(a), asdict(replace(b, task=a.task)))
        self.assertEqual(
            np.bincount([i for _, i in scenes]).tolist(), [140] * 6 + [42] * 20
        )


@unittest.skipUnless(
    (ROOT / "nist17.mp4").exists(), "fetch the real training source first"
)
class VideoTransferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cap = cv2.VideoCapture(str(ROOT / "nist17.mp4"))
        try:
            cls.insert, cls.twist = [infer(clip(cap, t, 60)) for t in [29.06, 39.7]]
        finally:
            cap.release()

    def test_same_scene_two_demonstrations(self):
        obs = Sensing(
            np.zeros(3),
            np.eye(3),
            np.array([[0.01, 0.2, 0.007], [-0.01, -0.2, -0.007]]),
            11.0,
            1.8,
        )
        shaft, p1 = plan(obs, self.insert)
        screw, p2 = plan(obs, self.twist)
        self.assertIn("insert", p1)
        self.assertNotIn("drive", p1)
        self.assertNotIn("insert", p2)
        self.assertIn("drive", p2)
        self.assertAlmostEqual(max(k[1] for k in screw) - screw[0][1], self.twist.swing)
        # Substituting a zero displacement field must leave the initial transverse
        # error in place through the last step, even with all phases enabled.
        idle = replace(self.insert, field=np.zeros((2, 2)))
        frozen, _ = plan(obs, idle)
        np.testing.assert_allclose(frozen[-1][0][:, [0, 2]], obs.start[:, [0, 2]])
        self.assertLess(
            np.linalg.norm(np.diff(shaft[-1][0][:, [0, 2]], axis=0)), 0.0001
        )

    def test_rejected_clip_has_no_motion(self):
        held = replace(self.twist, readiness=-1)
        self.assertEqual(held.action, "abstain")
        with self.assertRaisesRegex(ValueError, "未执行"):
            plan(None, held)

    def test_physics_does_not_supply_action(self):
        robot = Robot()
        (shaft, _), (thread, _) = list(jobs(1))
        for scene, good, bad in [
            (shaft, self.insert, self.twist),
            (thread, self.twist, self.insert),
        ]:
            right = run_trial(robot, scene, good)
            wrong = run_trial(robot, scene, bad)
            self.assertTrue(right["success"], right)
            self.assertFalse(wrong["success"], wrong)
            self.assertNotEqual(right["decision"], wrong["decision"])
