"""Fixed-window estimation, asynchronous IK, collision geometry and MPC."""
import unittest

import numpy as np

from nodes.retarget.demo import skeleton
from nodes.retarget.mapper import Mapper
from nodes.retarget.window import ArmGraph


class WindowTests(unittest.TestCase):
    def test_estimate_is_causal_bounded_and_forgets_a_gap(self):
        graph = ArmGraph()
        pose = np.array([[.3, .25, 0.], [.3, 0., 0.]])
        for i in range(10):
            noisy = pose.copy()
            noisy[0, 2] += (-1)**i*.008
            info = {}
            result = graph.update(noisy, i*33000, [.9, .7], "DEPTH", info)
        self.assertEqual(info["window_frames"], 6)
        self.assertLess(abs(result[0, 2]), .008)
        self.assertLessEqual(np.linalg.norm(result-noisy, axis=1).max(), .018)
        np.testing.assert_array_equal(graph.update(pose, 500000, [1, 1], "DEPTH", {}), pose)
        graph.update(noisy, 533000, [.9, .7], "MODEL", {})
        self.assertEqual(len(graph.history), 1)

    def test_crossing_votes_and_exit(self):
        pair = Mapper("config/retarget/aviator.yaml").pair
        cross = pair.crossing
        for i in range(1, 6):
            msg = skeleton(i, i*33333, "test")
            msg["pose"][15]["x"], msg["pose"][16]["x"] = ((.46, .54) if i <= 2 else (.54, .46))
            cross.observe(msg)
            self.assertEqual(cross.active, 2 <= i < 5)
        self.assertLess(cross.correction(np.zeros(3)) @ cross.lateral, 0.)


class ControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mapper = Mapper("config/retarget/aviator.yaml", "horizon")

    def test_mesh_coverage_and_hand_channel_order(self):
        m = self.mapper
        c = m.controller
        r = c.robot
        self.assertEqual(len(r.ids), 80)
        self.assertEqual(len(r.a), 2910)
        self.assertEqual(len(r.joints), 38)
        self.assertEqual(len(r.names), 26)
        self.assertEqual(np.sum(~r.same), 40*40)
        self.assertFalse(r.near(c.q))
        hand = m.sides["right"].hand
        c.feedback["hand"] = dict(sample_mono_us=70000, hands=dict(
            right=dict(valid=True, drive_position_normalized=[1., 0., 1., 1., 1., 1.])))
        actual = c.measure(71000)
        expected = hand.low.copy()
        thumb = hand.features.index("thumb")
        expected[thumb] = hand.high[thumb]
        np.testing.assert_allclose(actual[-6:], expected)
        np.testing.assert_allclose(actual[:-6], c.q[:-6])
        np.testing.assert_allclose(c.measure(130000), c.q)
        self.assertFalse(c.feedback_used)
        c.feedback.clear()

    def test_opposed_fingers_and_projection(self):
        c = self.mapper.controller
        drives = self.mapper.sides["left"].hand
        saved = drives.q.copy()
        start = c.q.copy()
        tracking = {k: dict(source="DEPTH", arm=False, hand=k == "left", arm_sample_us=0)
                    for k in self.mapper.sides}
        try:
            drives.q[:] = drives.high
            closed = start.copy()
            closed[7:13] = drives.q
            self.assertTrue(any(c.robot.pinch[k] for k in c.robot.near(closed)))
            for i in range(90):
                q, _ = c.control(tracking, 10000*(i+1), i == 0)
                self.assertFalse(c.robot.near(q))
                np.testing.assert_array_equal(q[:7], start[:7])
                np.testing.assert_array_equal(q[13:], start[13:])
            self.assertGreater(np.linalg.norm(q-start), .5)
        finally:
            drives.q[:] = saved
            c.q, c.rest = start, start.copy()
            c.u.fill(0.)
            c.prev.fill(0.)
            c.last = 0

    def test_ticks_do_not_create_new_observations(self):
        m = self.mapper
        c = m.controller
        for i in range(1, 16):
            stamp = 1000000+i*40000
            msg = skeleton(i, stamp, "test")
            result = m.process(msg, stamp+25000, "test")
            self.assertIsNotNone(result)
            for offset in (35000, 45000, 55000):
                before = c.q.copy()
                out = m.control(msg, None, stamp+offset)
                self.assertLessEqual(np.max(abs(c.q-before)-.01*c.speed), 1e-8)
                self.assertFalse(c.robot.near(c.q))
                self.assertEqual(m.skeleton.stamp, stamp)
        self.assertEqual(out["tracking"]["left"]["arm_sample_us"], stamp)
        self.assertEqual(m.skeleton.arms["left"].graph.history[-1][0], stamp)
        self.assertIsNone(m.control(msg, None, stamp+200000))
        self.assertEqual(c.u.shape, (12, 26))
        self.assertGreater(np.linalg.eigvalsh(c.h).min(), 0.)
        path = before+c.t @ c.u
        self.assertTrue((path >= c.low-1e-8).all() and (path <= c.high+1e-8).all())

    def test_predicted_state_matches_servo_rollout(self):
        c = self.mapper.controller
        c.matrices(.01)
        a = np.exp(-.01/.085)
        u = np.random.default_rng(1).normal(0, .01, c.u.shape)
        x = c.q+.07
        predicted = c.q+c.decay*(x-c.q)+c.response @ u
        for cmd, result in zip(c.q+c.t @ u, predicted):
            x = a*x+(1-a)*cmd
            np.testing.assert_allclose(result, x)


if __name__ == "__main__":
    unittest.main()
