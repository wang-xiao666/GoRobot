"""Motion memory and occlusion checks with a known, robot-independent skeleton."""
import json
import unittest

import cv2
import numpy as np

from nodes.retarget.demo import skeleton
from nodes.retarget.filters import StillnessGate
from nodes.retarget.mapper import Mapper
from nodes.retarget.skeleton import HumanSkeleton
from tests.retarget_benchmark import noisy_skeletons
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


class StillnessTests(unittest.TestCase):
    def test_noise_stops_before_ik_with_fresh_tracking(self):
        for hz in (15, 30):
            mapper = Mapper(PROFILE)
            raw, goals, joints = [], [], []
            for msg in noisy_skeletons(hz, 5):
                result = mapper.process(msg, msg["sample_mono_us"], msg["clock_id"])
                if msg["sequence"] <= 2*hz:
                    continue
                raw.append(msg["pose"][15]["camera_m"])
                targets = []
                for state in result["tracking"].values():
                    self.assertTrue(state["arm"] and state["hand"])
                    self.assertEqual(state["arm_sample_us"], msg["sample_mono_us"])
                    self.assertTrue(state["pose_still"] and state["palm_still"])
                    targets.extend(state["wrist_goal_m"])
                goals.append(targets)
                joints.append(np.concatenate([s.arm.q for s in mapper.sides.values()]))
            self.assertGreater(np.linalg.norm(np.std(raw, axis=0)), .004)
            self.assertLess(np.linalg.norm(np.std(goals, axis=0)), .0005)
            self.assertLess(np.ptp(np.degrees(joints), axis=0).max(), 1.)

    def test_slow_small_wrist_motion(self):
        mapper = Mapper(PROFILE)
        for i in range(1, 81):
            msg = camera(i, "bent")
            dx = .0005*np.clip(i-55, 0, 18)
            point = msg["pose"][15]
            for key in ("camera_m", "model_m"):
                point[key][0] += dx
            point["x"] += .5625*dx/1.5
            state = step(mapper, msg)["tracking"]["left"]
            if i == 55:
                self.assertTrue(state["pose_still"])
                start = np.array(state["wrist_goal_m"])
                q = mapper.sides["left"].arm.q.copy()
            if i == 59:
                self.assertFalse(state["pose_still"])
        self.assertGreater(np.linalg.norm(state["wrist_goal_m"]-start), .006)
        self.assertGreater(np.linalg.norm(mapper.sides["left"].arm.q-q), np.radians(1))

    def test_static_occlusion_does_not_extrapolate_noise(self):
        mapper = Mapper(PROFILE)
        for i, msg in enumerate(noisy_skeletons(30, 4), 1):
            if i > 100:
                msg["pose"][13], msg["pose"][15], msg["hands"] = {}, {}, []
            state = mapper.process(msg, msg["sample_mono_us"], msg["clock_id"])["tracking"]["left"]
            if i == 100:
                goal, stamp = state["wrist_goal_m"], state["arm_sample_us"]
            elif 100 < i < 105:
                self.assertEqual(state["fit"], "PREDICTED")
                self.assertEqual(state["arm_sample_us"], stamp)
                np.testing.assert_allclose(state["wrist_goal_m"], goal)
            elif i >= 105:
                self.assertFalse(state["arm"])

    def test_fingers_independent_of_static_arm(self):
        mapper = Mapper(PROFILE)
        commands = []
        for i in range(1, 75):
            stamp = 1000000+i*33333
            msg = skeleton(43, stamp, "local")
            msg["sequence"] = i
            hand = skeleton(i, stamp, "local")["hands"][0]
            for p, moving in zip(msg["hands"][0]["landmarks"], hand["landmarks"]):
                p["model_m"] = moving["model_m"]
            state = step(mapper, msg)["tracking"]["left"]
            if i > 25:
                self.assertTrue(state["pose_still"] and state["hand"])
                commands.append(mapper.sides["left"].hand.q.copy())
        self.assertGreater(np.ptp(commands, axis=0).max(), .1)

    def test_step_motion_and_gap(self):
        for distance, frames in ((.008, 4), (.04, 1), (.004, 1)):
            gate = StillnessGate(.016)
            for i in range(12):
                gate.update(np.zeros(3), np.zeros(3), i*33333)
            self.assertIsNotNone(gate.anchor)
            delta = np.array([distance, 0., 0.])
            for i in range(frames):
                stamp = (12+i)*33333 + (200000 if distance == .004 else 0)
                emitted = gate.update(delta, delta, stamp)
            np.testing.assert_allclose(emitted, delta)
            self.assertIsNone(gate.anchor)

    def test_palm_jitter_and_deliberate_rotation(self):
        gate = StillnessGate(2*np.sqrt(2)*np.sin(np.radians(3.)/2), angular=True)
        for i, degrees in enumerate([0.]*12 + [.6, -.5, .4, -.3, 4., 4., 12.]):
            rotation = cv2.Rodrigues(np.array([0., 0., np.radians(degrees)]))[0]
            emitted = gate.update(rotation, rotation, i*33333)
            if i <= 16:
                np.testing.assert_allclose(emitted, np.eye(3))
            elif i == 17:
                self.assertGreater(np.linalg.norm(emitted-np.eye(3)), 0.)
                np.testing.assert_allclose(emitted @ emitted.T, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(emitted, rotation)
        self.assertIsNone(gate.anchor)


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
