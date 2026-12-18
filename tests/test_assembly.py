import itertools
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nodes.assembly.arm import Arm
from nodes.assembly.data import prefix
from nodes.assembly.evaluate import audit, score
from nodes.assembly.policy import predict
from nodes.assembly.scenes import GRIDS, TASKS, scenes

ROOT = Path(__file__).resolve().parents[1]


class AssemblyTests(unittest.TestCase):
    def test_grids(self):
        for a, b in itertools.combinations(GRIDS.values(), 2):
            for x, y in zip(a, b):
                self.assertTrue(set(x).isdisjoint(y))

    def test_disjoint_prefix_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            for split in ("train", "val"):
                folder = Path(tmp) / split
                folder.mkdir()
                row = next(scenes(split, "shaft", 1, 7))
                row.update(sha256=split, prefix_sha256="shared")
                (folder / "manifest.json").write_text(json.dumps([row]))
            with self.assertRaisesRegex(ValueError, "prefix_sha256"):
                audit(Path(tmp), "val")

    def test_frozen_model_on_calibrated_clips(self):
        arm = Arm()
        for task in TASKS:
            s = list(scenes("val", task, 4, 72631))[3]
            frames = prefix(ROOT / "docs/assembly" / (s["id"] + ".mp4"))
            with np.load(ROOT / "models/assembly/policy.npz") as model:
                actions = predict(model, task, frames)
            self.assertEqual(actions.shape, (53, 6))
            trace, _, _ = arm.execute(np.asarray(s["start"]), actions)
            self.assertTrue(score(s, trace)["success"])
            if task == "thread":
                trace[:, 6] *= -1
            else:
                trace[:, 0] += 2
            self.assertFalse(score(s, trace)["success"])

    def test_midway_interference(self):
        s = {"bore": [0.0, 0.0, 0.0], "angles": [0, 0], "diameter": 10.0, "task": "shaft"}
        trace = np.zeros((12, 7))
        trace[:, 2] = np.arange(1, -11, -1)
        trace[:, 5] = 1.0
        self.assertTrue(score(s, trace)["success"])
        trace[5, 1] = 0.6
        self.assertEqual(score(s, trace)["reason"], "interference")

    def test_viewer_samples_actual_trace_without_changing_it(self):
        arm = Arm()
        row = list(scenes("val", "thread", 4, 72631))[3]
        frames = prefix(ROOT / "docs/assembly" / (row["id"] + ".mp4"))
        with np.load(ROOT / "models/assembly/policy.npz") as model:
            actions = predict(model, "thread", frames)
        start = np.asarray(row["start"])
        expected, _, _ = arm.execute(start, actions)
        samples = {}

        def observe(i, count, frame):
            self.assertEqual(count, len(expected))
            samples[i] = frame.copy()

        actual, _, _ = arm.execute(start, actions, observe)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual((min(samples), max(samples)), (0, len(expected) - 1))
        for i, frame in samples.items():
            np.testing.assert_allclose((frame[:3] - arm.origin) @ arm.frame * 1000, actual[i, :3])
            self.assertEqual(frame[6], actual[i, 6])

    def test_missed_or_incomplete_insertion(self):
        s = {"bore": [0.0, 0.0, 0.0], "angles": [0, 0], "diameter": 10.0, "task": "shaft"}
        trace = np.zeros((12, 7))
        trace[:, 2] = 1.0
        trace[:, 5] = 1.0
        self.assertFalse(score(s, trace)["success"])
        trace[3:, 2] = -2.0
        self.assertEqual(score(s, trace)["reason"], "depth")
