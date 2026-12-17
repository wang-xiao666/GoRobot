"""Independent checks for causal prediction and the two-chain solver."""
import unittest

import cv2
import numpy as np

from nodes.retarget.cooperative import box_step, palm_pose, refine, relative
from nodes.retarget.estimation import estimate
from nodes.retarget.mapper import Mapper
from nodes.retarget.memory import MotionMemory, bones
from tests.test_reconstruction import PROFILE, camera, run


class EstimationTests(unittest.TestCase):
    def test_per_bone_lead_stop_reverse_and_uncertainty(self):
        memory = MotionMemory()

        def pose(i):
            a = i*.035
            return np.array([[.30+.25*np.sin(a), .25*np.cos(a), 0.], [.30, 0., 0.]])

        for i in range(1, 14):
            memory.update(pose(i), i*33333, [1., 1.])
        previous = memory.position.copy()

        def predict(i, quality=.9, age=25000):
            state = {}
            body = estimate(memory, pose(i), pose(13), [.9, quality], 14*33333, age, 30., state)
            np.testing.assert_allclose(np.linalg.norm(bones(body), axis=1), [.30, .25])
            return state.get("lead_ms", [0., 0.])

        self.assertGreater(predict(14)[1], 10)
        self.assertEqual(predict(14)[0], 0.)
        self.assertLessEqual(predict(14, age=5000)[1], 5.)
        for i in (12, 13):
            self.assertEqual(predict(i)[1], 0.)
        self.assertEqual(predict(14, quality=.3)[1], 0.)
        self.assertEqual(predict(14, age=95000)[1], 0.)
        memory.cov[1, 0, 0] = .1**2
        self.assertEqual(predict(14)[1], 0.)
        np.testing.assert_array_equal(memory.position, previous)
        self.assertEqual(memory.stamp, 13*33333)

    def test_weak_observation_and_innovation_gate(self):
        memory = MotionMemory()
        true = np.array([[.30, .25, 0.], [.30, 0., 0.]])
        for i in range(1, 16):
            memory.update(true, i*33333, [1., 1.])
        state = {}
        noisy = true.copy()
        noisy[0, 2] += .012
        result = estimate(memory, noisy, true, [.95, .35], 16*33333, 20000, 0, state)
        self.assertLess(abs(result[0, 2]), .006)
        self.assertEqual(state["prior_weight"][0], 0.)
        noisy[0, 2] = .20
        self.assertIs(estimate(memory, noisy, true, [.95, .35], 16*33333, 20000, 0, state), noisy)

    def test_bending_phase_and_tracking(self):
        lags = []
        for mode in ("classic", "advanced"):
            m = Mapper(PROFILE, mode)
            samples = []
            for i in range(1, 241):
                msg = camera(i, "bent")
                bend = 90+30*np.sin(np.pi*i/30)
                p = np.array([.5+.25*np.cos(np.radians(bend)), -.25*np.sin(np.radians(bend)), 1.5])
                msg["pose"][15].update(camera_m=p, model_m=p, x=.5+.5625*p[0]/p[2], y=.5+p[1]/p[2])
                s = m.process(msg, msg["sample_mono_us"]+25000, "local")["tracking"]["left"]
                if i > 60:
                    self.assertTrue(s["arm"])
                    samples.append([bend, s["command_flex_deg"]])
            angles = np.array(samples)
            phase = np.exp(1j*np.pi*np.arange(len(angles))/30) @ (angles-90)
            self.assertTrue(.90 < abs(phase[1]/phase[0]) < 1.1)
            lags.append((1000*np.angle(phase[1]/phase[0])/np.pi,
                         np.mean(abs(angles[:, 0]-angles[:, 1]))))
        print("Classic/advanced 0.5 Hz mapping phase ms, MAE deg", np.round(lags, 3))
        self.assertLess(lags[1][0], lags[0][0]-8.)
        self.assertLess(lags[1][1], lags[0][1])

    def test_non_anatomical_robot_uses_generic_solver(self):
        path = "config/retarget/gantry.yaml"
        old, new = Mapper(path), Mapper(path, "advanced")
        self.assertIsNone(new.pair)
        for i in range(1, 15):
            msg = camera(i, "bent")
            now = msg["sample_mono_us"]+25000
            baseline = old.process(msg, now, "local")
            result = new.process(msg, now, "local")
            self.assertEqual(result["positions"], baseline["positions"])
        self.assertTrue(result["tracking"]["left"]["arm"])

    def test_unchanged_watchdog_and_session_reset(self):
        m = Mapper(PROFILE, "advanced")
        for i in range(1, 21):
            msg = camera(i, "bent")
            run(m, msg)
        for i in range(21, 29):
            hidden = camera(i, "bent")
            hidden["pose"][13] = {}
            state = run(m, hidden)
            self.assertNotIn("lead_ms", state)
            self.assertNotIn("pair_qp", state)
            if i <= 24:
                self.assertEqual(state["arm_sample_us"], msg["sample_mono_us"])
            else:
                self.assertFalse(state["arm"])
        restart = dict(camera(29, "bent"), session_id="fresh")
        self.assertFalse(run(m, restart)["arm"])


class CooperativeTests(unittest.TestCase):
    def setUp(self):
        self.m = Mapper(PROFILE, "advanced")
        self.sides = list(self.m.sides.values())

    def test_relative_jacobian_in_moving_frame(self):
        def task(q):
            poses = []
            for side, value, offset in zip(self.sides, np.split(q, 2), self.m.pair.offsets):
                poses.append(palm_pose(side.arm.forward(value, side.anatomy.wrist), offset))
            return relative(*poses)

        q = np.concatenate([s.arm.q for s in self.sides])
        _, r, jp, jr = task(q)
        for step, linear, angular in zip(np.eye(len(q)), jp.T, jr.T):
            eps = 1e-5
            p1, r1, *_ = task(q+step*eps)
            p2, r2, *_ = task(q-step*eps)
            spin = (r1-r2) @ r.T/(2*eps)
            np.testing.assert_allclose((p1-p2)/(2*eps), linear, atol=1e-7)
            np.testing.assert_allclose([spin[2, 1], spin[0, 2], spin[1, 0]], angular, atol=1e-7)

    def test_box_constraints(self):
        step = box_step(np.eye(3), np.array([1., -1., .02]), np.array([0., -.1, -.1]), np.array([0., .1, .1]))
        np.testing.assert_allclose(step, [0., -.1, .02/(1.+.12**2)])

    def test_atomic_pair_commit_and_motion_accounting(self):
        states, goals, before = {}, [], []
        for k, s, offset, sign in zip(("left", "right"), self.sides, self.m.pair.offsets, (1, -1)):
            a, ik, an = s.arm, s.shoulder_ik, s.anatomy
            q = a.q.copy()
            before.append(q)
            w, r, e, _ = a.forward(q, an.wrist)
            goal = w+np.array([.01*sign, 0., 0.])
            rot = cv2.Rodrigues(np.array([0., .022*sign, 0.]))[0] @ r
            goals.append(goal+rot @ offset)
            s.pending = goal, e, (an.index, q[an.index]), rot, .04
            budgets = np.full_like(q, .01)
            budgets[0] = 0.
            ik.proposal = q, -a.speed*.04, a.speed*.04, budgets
            ik.travel = [(.04, np.zeros_like(q))]
            flex = np.degrees(an.sign*(q[an.index]-an.straight))
            states[k] = dict(pair_weight=1., fit="RAW", palm=True, hand=True, arm=True,
                             source="DEPTH", palm_depth=True, shoulder_sigma=.5, wrist_error_m=.01,
                             command_flex_deg=flex, target_flex_deg=flex, palm_error_deg=np.degrees(.022))
        for x in states.values():
            x["palm_delta_m"] = (goals[0]-goals[1]).tolist()
        states["right"]["fit"] = "PREDICTED"
        refine(self.m.pair, states)
        for side, q in zip(self.sides, before):
            np.testing.assert_array_equal(side.arm.q, q)
        states["right"]["fit"] = "RAW"
        refine(self.m.pair, states)
        for side, q, state in zip(self.sides, before, states.values()):
            self.assertTrue(state.get("pair_qp"))
            self.assertLess(state["pair_error_mm"][1], state["pair_error_mm"][0])
            step = side.arm.q-q
            self.assertEqual(step[0], 0.)
            self.assertLessEqual(max(abs(step)), .01000001)
            np.testing.assert_allclose(side.arm.velocity, step/.04)
            np.testing.assert_allclose(side.shoulder_ik.travel[-1][1], abs(step))
