"""A confident foreground return must not reverse the shoulder or wrist."""
import unittest

import numpy as np

from nodes.retarget.filters import MotionTrend
from nodes.retarget.mapper import Mapper
from nodes.retarget.skeleton import HumanSkeleton
from tests.test_reconstruction import PROFILE, camera, run


def overlap(i, angle=178., model_bend=90., flat_depth=False):
    msg = camera(i, "bent")
    # The wrist is in front of its own shoulder. Foreground stereo samples
    # at the shoulder and wrist are nearly coincident, with plausible lengths.
    for field, bend in (("camera_m", angle), ("model_m", model_bend)):
        theta = np.radians(bend)
        wrist = [.5+.25*np.cos(theta), 0., 1.5-.25*np.sin(theta)]
        if flat_depth and field == "camera_m":
            wrist[1], wrist[2] = wrist[2]-1.5, 1.5
        msg["pose"][15][field] = wrist
    for index in (11, 13, 15):
        p = msg["pose"][index]
        x, y, z = p["camera_m"]
        p.update(x=.5+.5625*x/z, y=.5+y/z, depth_quality=.99)
    return msg


class FlipTests(unittest.TestCase):
    def test_persistent_overlap_and_recovery(self):
        mapper = Mapper(PROFILE)
        for i in range(1, 46):
            run(mapper, overlap(i, 90))
        before = mapper.sides["left"].arm.q.copy()
        fit = mapper.skeleton.arms["left"].fit
        learned = fit.learned
        for i in range(46, 136):
            r = run(mapper, overlap(i, 178 if i % 2 else 144, flat_depth=True))
            self.assertEqual(r["depth_rejection"], "DEPTH_FOLD")
            self.assertEqual(r["source"], "MODEL")
            self.assertTrue(r["arm"])
            self.assertLess(abs(r["human_flex_deg"]-90), .1)
            self.assertEqual(fit.learned, learned)
            self.assertLess(np.max(abs(mapper.sides["left"].arm.q-before)), np.radians(1))
        self.assertEqual(run(mapper, overlap(136, 90))["source"], "DEPTH")

    def test_no_history_strict_mode_and_bad_model(self):
        for strict, bend, expected in [(False, 90, "MODEL"), (True, 90, "HOLD"), (False, 175, "HOLD")]:
            model = HumanSkeleton({"model_fallback": not strict})
            for i in range(1, 14):
                msg = overlap(i, model_bend=bend)
                frame = model.process(msg, msg["sample_mono_us"]+25000, "local")
                arm = frame.arms["left"]
                self.assertEqual(arm.observation.source, expected)
                self.assertFalse(model.tracker.limbs["left"].lengths)
                self.assertFalse(model.arms["left"].fit.history)
                self.assertEqual(bool(arm.sample_us), expected == "MODEL" and i >= 3)
                if i >= 3:
                    self.assertTrue(frame.arms["right"].sample_us)

    def test_real_deep_bend_and_model_outlier(self):
        mapper = Mapper(PROFILE)
        for i in range(1, 36):
            state = run(mapper, overlap(i, 143, 143 if i < 32 else 90))
            self.assertEqual(state["source"], "DEPTH")
        self.assertAlmostEqual(state["human_flex_deg"], 143., places=3)

    def test_motion_trend_rejects_a_single_jump(self):
        trend = MotionTrend(.015)
        for i in range(12):
            self.assertFalse(trend.update(np.array([float(i > 4)]), i*33333))
        for i in range(12, 24):
            moving = trend.update(np.array([.001*i]), i*33333)
        self.assertTrue(moving)

    def test_command_error_and_lag_during_conflict(self):
        for amplitude, noise in ((5, 0.), (36, 0.), (36, .002)):
            mapper = Mapper(PROFILE)
            rng = np.random.default_rng(16)
            samples = []
            for i in range(1, 181):
                true = 90+amplitude*np.sin(np.pi*i/30)
                msg = overlap(i, model_bend=true)
                if noise:
                    for k in (11, 13, 15):
                        msg["pose"][k]["model_m"] += rng.normal(0., noise, 3)
                state = run(mapper, msg)
                if i > 60:
                    self.assertTrue(state["arm"])
                    samples.append([true, state["command_flex_deg"]])
            samples = np.array(samples)
            error = np.abs(samples[:, 0]-samples[:, 1])
            phase = np.exp(1j*np.pi*np.arange(len(samples))/30) @ (samples-90)
            lag = 1000*np.angle(phase[1]/phase[0])/np.pi
            print("Model fallback noise (mm), amplitude, MAE, p95 (deg), phase lag (ms)",
                  np.round([1000*noise, amplitude, error.mean(), np.percentile(error, 95), lag], 2))
            self.assertLess(error.mean(), 5)
            self.assertLess(np.percentile(error, 95), 10)
            self.assertLess(abs(lag), 100)
            self.assertGreater(abs(phase[1]/phase[0]), .85)

    def test_recovery_step(self):
        mapper = Mapper(PROFILE)
        for i in range(1, 26):
            run(mapper, overlap(i, 90))
        for i in range(26, 36):
            self.assertFalse(run(mapper, overlap(i, 178, 175))["arm"])
        for i in range(36, 50):
            msg = overlap(i, 55, 55)
            state = run(mapper, msg)
            if state["arm"]:
                self.assertIn("arm_recovered_ms", state)
                self.assertAlmostEqual(state["max_step_deg"], 5.)
                return
        self.fail("no recovery")
