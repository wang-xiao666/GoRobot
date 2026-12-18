import json
import unittest

import mujoco as mj
import numpy as np

from nodes.bimanual.evaluate import GRIDS, cases, judge
from nodes.bimanual.learn import MODEL, load
from nodes.bimanual.rig import Robot
from nodes.bimanual.task import configure, execute, rot


class BimanualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = Robot()
        cls.policy = load()
        cls.scenes = list(cases("val", 1))

    def test_data_boundary(self):
        meta = json.loads(MODEL.with_suffix(".json").read_text())
        self.assertTrue(set(meta["kit_train"]).isdisjoint(meta["kit_unseen"]))
        self.assertTrue(set(meta["kit_train_frames"]).isdisjoint(meta["kit_test_frames"]))
        for dev, val in zip(GRIDS["dev"], GRIDS["val"]):
            self.assertTrue(set(dev).isdisjoint(val))

    def test_radial_clearance(self):
        r = self.robot
        for s in self.scenes:
            configure(r, s)
            for angle in np.linspace(0, 2 * np.pi, 12, endpoint=False):
                for offset, hit in [(0.4, False), (0.9, True)]:
                    r.d.qpos[38:41] = s.goal[0]
                    r.d.qpos[41:44] = s.goal[1] + rot(angle) @ np.array([offset * 0.001, 0.006, 0])
                    mj.mj_forward(r.m, r.d)
                    touching = np.any(r.d.contact.geom == r.m.geom("peg").id)
                    self.assertEqual(touching, hit)

    def test_tool_contacts(self):
        self.assertEqual(self.robot.m.neq, 0)
        self.assertEqual(self.robot.m.nu, 0)
        for s in self.scenes:
            result = execute(self.robot, s, self.policy)
            self.assertFalse(judge(s, result))
            self.assertGreaterEqual(result["both"], 0.99)

    def test_cannot_pass_without_grip(self):
        for side in ["left", "right"]:
            policy = {**self.policy, side: np.zeros(1001)}
            s = self.scenes[0]
            self.assertTrue(judge(s, execute(self.robot, s, policy)))

    def test_cannot_pass_without_wrist(self):
        s = self.scenes[1]
        result = execute(
            self.robot, s, {**self.policy, "drive": np.zeros(1001), "return": np.ones(1001)}
        )
        self.assertLess(result["turns"], 0.1)
        self.assertTrue(judge(s, result))

    def test_short_turn_is_rejected(self):
        s = list(cases("val", 840))[840 + 197]
        result = execute(self.robot, s, self.policy)
        self.assertEqual(judge(s, result), "rotation")
