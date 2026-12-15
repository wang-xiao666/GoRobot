"""Motion memory and occlusion checks with a known, robot-independent skeleton."""
import json
import unittest

import numpy as np

from nodes.retarget.mapper import Mapper
from nodes.retarget.skeleton import HumanSkeleton
from tests.test_reconstruction import camera, PROFILE
from tests.test_torso import motion


def step(model, msg, delay=20000):
    return model.process(msg, msg["sample_mono_us"]+delay, "local")


def warmup(**kwargs):
    model = HumanSkeleton(kwargs)
    for i in range(1, 21):
        step(model, camera(i, "bent"))
    return model


def masked(i, *indices):
    msg = camera(i, "bent")
    for idx in indices:
        msg["pose"][idx] = {}
    return msg


class SkeletonTests(unittest.TestCase):
    def test_occlusion_and_expiry(self):
        for hidden in [(15,), (13, 15), (13,)]:
            model = warmup()
            anchor = model.arms["left"].fit.stamp
            scores = []
            for i in range(21, 28):
                frame = step(model, masked(i, *hidden))
                left, right = frame.arms["left"], frame.arms["right"]
                self.assertIsNotNone(right.observation.body)
                self.assertEqual(right.sample_us, model.stamp)
                self.assertEqual(model.arms["left"].fit.stamp, anchor)
                json.dumps(left.state, allow_nan=False)
                if i >= 25:
                    self.assertEqual(left.sample_us, 0)
                    self.assertIsNone(left.observation.body)
                    self.assertEqual(left.state["status"], "HOLD")
                    continue
                self.assertEqual(left.sample_us, anchor)
                self.assertIsNone(left.observation.hand)
                self.assertEqual(left.state["fit"], "PREDICTED")
                for idx, key in ((13, "elbow"), (15, "wrist")):
                    joint = left.state["joints"][key]
                    if idx in hidden:
                        self.assertEqual(joint["status"], "PREDICTED")
                        self.assertIn("uv", joint)
                    else:
                        self.assertEqual(joint["status"], "OBSERVED")
                scores.append(left.state["joints"][left.state["predicted"][0]]["confidence"])
                w, e = left.observation.body
                np.testing.assert_allclose([np.linalg.norm(e), np.linalg.norm(w-e)], [.3, .25])
            self.assertTrue(np.all(np.diff(scores) < 0))

    def test_sweep_better_than_freeze(self):
        model = HumanSkeleton()
        for i in range(1, 24):
            msg = camera(i, "bent")
            angle = (i-20)*.045
            true = [.3+.25*np.sin(angle), -.25*np.cos(angle), 0.]
            if i <= 20:
                p = np.array(true)+msg["pose"][11]["camera_m"]
                msg["pose"][15].update(camera_m=p, model_m=p, x=.5+.5625*p[0]/p[2], y=.5+p[1]/p[2])
            else:
                msg["pose"][15]["visibility"] = .1
            arm = step(model, msg).arms["left"]
            if i == 20:
                last = arm.observation.body[0]
        self.assertEqual(arm.state["predicted"], ["wrist"])
        self.assertLess(np.linalg.norm(arm.observation.body[0]-true), .6*np.linalg.norm(last-true))

    def test_measured_elbow_and_reacquisition(self):
        model = warmup()
        msg = masked(21, 15)
        msg["pose"][13]["camera_m"][1] += .04
        w, e = step(model, msg).arms["left"].observation.body
        self.assertGreater(e[1], 0.)
        self.assertGreater(w[1], -.25)
        arm = step(model, camera(22, "bent")).arms["left"]
        self.assertEqual(arm.state["reacquired_ms"], 66)
        self.assertEqual(arm.sample_us, model.stamp)
        self.assertEqual(arm.state["fit"], "RAW")

    def test_waist_rotation_does_not_move_occluded_arm(self):
        model = HumanSkeleton({"reference_frame": {"mode": "torso"}})
        for i in range(1, 35):
            msg = motion(i, yaw=.8*i)
            if i > 30:
                msg["pose"][13], msg["pose"][15] = {}, {}
            arm = step(model, msg).arms["left"]
            if i == 30:
                before = arm.observation.body
            if i > 30:
                self.assertEqual(arm.state["fit"], "PREDICTED")
                self.assertIsNotNone(arm.observation.hand)
                np.testing.assert_allclose(arm.observation.body, before, atol=.001)

    def test_foreground_wrist_and_missing_coordinates(self):
        model = warmup()
        msg = camera(21, "bent")
        pt = msg["pose"][15]
        pt["camera_m"][2] -= .25
        msg["pose"][16] = pt.copy()
        arm = step(model, msg).arms["left"]
        self.assertEqual(arm.state["occluded"], ["wrist"])
        self.assertEqual(arm.state["predicted"], ["wrist"])
        msg = camera(22, "bent")
        msg["pose"][15].update(model_m=None, camera_m=None)
        self.assertEqual(step(model, msg).arms["left"].state["predicted"], ["wrist"])

    def test_no_anchor_or_stale(self):
        for kwargs in ({"prediction_ms": 0}, {"coordinates": "camera_m"}, {"model_fallback": False}):
            arm = step(warmup(**kwargs), masked(21, 15)).arms["left"]
            self.assertIsNone(arm.observation.body)
        with self.assertRaises(ValueError):
            HumanSkeleton({"prediction_ms": 200})
        for change in ("session", "depth", "shoulder", "lost", "delay", "gap"):
            model = warmup()
            msg = masked(21, 15)
            if change == "session":
                msg["session_id"] = "another"
            elif change == "depth":
                msg["pose"][11]["depth_quality"] = .1
            elif change == "shoulder":
                msg["pose"][11] = {}
            elif change == "lost":
                msg.update(valid=False, pose=[])
            elif change == "gap":
                msg["sample_mono_us"] += 300000
            arm = step(model, msg, 170000 if change == "delay" else 20000).arms["left"]
            self.assertIsNone(arm.observation.body, change)
            self.assertEqual(arm.sample_us, 0)

    def test_timestamp_reaches_simulation_command(self):
        m = Mapper(PROFILE)
        for i in range(1, 21):
            last = step(m, camera(i, "bent"))["tracking"]["left"]
        for i in range(21, 26):
            msg = masked(i, 13, 15)
            state = step(m, msg)["tracking"]["left"]
            self.assertEqual(state["arm_sample_us"], last["arm_sample_us"] if i < 25 else 0)
            self.assertEqual(state["arm"], i < 25)
            self.assertFalse(state["hand"])
            self.assertIsNone(step(m, msg))
