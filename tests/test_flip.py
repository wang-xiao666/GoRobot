"""A confident foreground return must not reverse the shoulder or wrist."""
import unittest

import numpy as np

from nodes.retarget.filters import MotionTrend
from nodes.retarget.kinematics import rotation
from nodes.retarget.mapper import Mapper
from nodes.retarget.prior import ArmPrior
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


class MotionPriorTests(unittest.TestCase):
    @staticmethod
    def reach(i, bend):
        # Keep the shoulder-to-wrist ray fixed. Negative angles deliberately
        # put the detected elbow on the opposite side of that ray.
        msg = camera(i, "forward")
        origin = msg["pose"][11]["camera_m"]
        theta = np.radians(bend/2)
        elbow = np.array([.25*np.sin(theta), 0., -.25*np.cos(theta)])
        wrist = np.array([0., 0., -.5*np.cos(theta)])
        for j, point in ((13, origin+elbow), (15, origin+wrist)):
            msg["pose"][j].update(camera_m=point.tolist(), model_m=point.tolist(),
                                  x=.5+.5625*point[0]/point[2], y=.5+point[1]/point[2])
        return msg

    def test_100_extensions_with_reversed_elbow_noise(self):
        mapper = Mapper(PROFILE)
        for i in range(1, 65):
            run(mapper, self.reach(i, 60))
        side = mapper.sides["left"]
        cycle = [*range(60, -1, -5), 0, -7, -14, -18, -12, -8, -4, 0,
                 *range(0, 61, 5), 60, 60, 60, 60]
        for _ in range(100):
            flex = []
            for angle in cycle:
                i += 1
                x = run(mapper, self.reach(i, angle))
                self.assertTrue(x["arm"])
                self.assertGreaterEqual(x["body_m"][1][0], -1e-6)
                self.assertLess(abs(np.degrees(side.arm.q[2])), 1.)
                self.assertGreaterEqual(side.arm.q[3], side.anatomy.straight-1e-9)
                flex.append(x["command_flex_deg"])
            self.assertAlmostEqual(min(flex), 0., places=5)
            self.assertGreater(flex[-1], 50.)

    def test_plane_transport_and_prediction(self):
        prior = ArmPrior({})
        body = np.array([[0., 0., -.4], [.15, 0., -.2]])
        prior.constrain(body, 100000, False, {})
        rot = rotation([0., .3, 0.])
        expected = body @ rot.T
        wrong = body.copy()
        wrong[1, 0] *= -1
        wrong = wrong @ rot.T
        for stamp in (133333, 166666, 199999):
            result = prior.constrain(wrong, stamp, True, {})
            np.testing.assert_allclose(result, expected, atol=1e-8)
        self.assertEqual(prior.plane_stamp, 100000)
        for stamp in (200000, 233333):
            np.testing.assert_allclose(prior.constrain(wrong, stamp, False, {}), expected, atol=1e-8)
        info = {}
        w, e = prior.constrain(wrong, 266666, False, info)
        self.assertEqual(info["plane_prior"], "LIMITED")
        np.testing.assert_allclose(w, expected[0])
        np.testing.assert_allclose([np.linalg.norm(e), np.linalg.norm(w-e)], [.25, .25])
        self.assertLess(np.linalg.norm(e-expected[1]), .022)
        prior.reset()
        np.testing.assert_allclose(prior.constrain(wrong, 300000, False, {}), wrong)

    def test_human_flex_cap_and_signed_robot_limit(self):
        p = ArmPrior({})
        theta = np.radians(155)
        e = np.array([.3, 0., 0.])
        w = e+.25*np.array([np.cos(theta), np.sin(theta), 0.])
        wrist, elbow = p.constrain(np.array([w, e]), 1, False, {})
        np.testing.assert_allclose([np.linalg.norm(elbow), np.linalg.norm(wrist-elbow)], [.3, .25])
        self.assertAlmostEqual(np.degrees(np.arccos(elbow @ (wrist-elbow)/.075)), 150.)
        self.assertIsNone(p.constrain(np.zeros((2, 3)), 1000, False, {}))
        for side in Mapper(PROFILE).sides.values():
            arm, an = side.arm, side.anatomy
            i = an.index
            arm.q[i] = an.straight
            w, _, e, _ = arm.forward(arm.q, an.wrist)
            side.shoulder_ik.solve(arm, w, None, e, 1/30, side.weights, (i, an.straight-.2), {})
            self.assertAlmostEqual(arm.q[i], an.straight)

    def test_palm_checks_follow_forearm_and_reject_one_frame_flip(self):
        prior = ArmPrior({})
        body = np.array([[.3, .25, 0.], [.3, 0., 0.]])
        prior.check_palm(np.eye(3), body, 100000, {})
        move = rotation([0., 0., 2.4])
        body = body @ move.T
        np.testing.assert_allclose(prior.check_palm(move, body, 133333, {}), move)
        flipped = move @ rotation([0., np.pi, 0.])
        info = {}
        np.testing.assert_allclose(prior.check_palm(flipped, body, 166666, info), move)
        self.assertEqual(info["wrist_prior"], "VERIFY")
        np.testing.assert_allclose(prior.check_palm(move, body, 199999, {}), move)
        prior.check_palm(flipped, body, 233332, {})
        np.testing.assert_allclose(prior.check_palm(flipped, body, 266665, {}), flipped)
        prior.reset()
        capped = prior.check_palm(move @ rotation([2., 0., 0.]), body, 300000, {})
        self.assertAlmostEqual(np.degrees(np.arccos(capped[:, 1] @ move[:, 1])), 95.)
        self.assertAlmostEqual(np.linalg.det(capped), 1.)
        self.assertIsNone(prior.check_palm(move @ rotation([np.pi, 0., 0.]), body, 333333, {}))

    def test_wrist_budget_counts_reversals(self):
        side = Mapper(PROFILE).sides["left"]
        arm, an = side.arm, side.anatomy
        start = arm.q.copy()
        history = [start.copy()]
        limited = False
        for i in range(45):
            target = start.copy()
            target[4] += np.radians(85 if (i//8) % 2 else -85)
            w, r, e, _ = arm.forward(target, an.wrist)
            state = {}
            side.shoulder_ik.solve(arm, w, r, e, 1/30, side.weights,
                                   (an.index, start[an.index]), state)
            limited |= state["wrist_limited"]
            history.append(arm.q.copy())
        self.assertTrue(limited)
        travel = abs(np.degrees(np.diff(history, axis=0)))[:, 4:]
        for k in range(len(travel)-14):
            self.assertLessEqual(max(travel[k:k+15].sum(axis=0)), 78.00001)
