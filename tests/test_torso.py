"""Rigid torso turns, independent shoulder motion, occlusions and re-entry."""
import unittest

import numpy as np

from nodes.retarget.demo import skeleton
from nodes.retarget.mapper import Mapper
from nodes.retarget.torso import Torso, turn

PROFILE = "config/retarget/aviator.yaml"


def motion(i, yaw=0., pitch=0., roll=0., hips=True, bend=90., close=False):
    msg = skeleton(1, 1000000+i*33333, "local")
    msg["sequence"] = i
    rot = (turn([0., np.radians(yaw), 0.]) @ turn([0., 0., np.radians(roll)])
           @ turn([np.radians(pitch), 0., 0.]))
    center = np.array([.07*np.sin(i*.04), -.08, 1.65])
    for j, sign in enumerate((1., -1.)):
        shoulder = np.array([.18*sign, 0., 0.])
        elbow = shoulder+[0., .30, 0.]
        wrist = elbow+.25*np.array([0., np.cos(np.radians(bend)), -np.sin(np.radians(bend))])
        if close:
            elbow = shoulder+[.05*sign, .18, -.22]
            wrist = np.array([.075*sign, .08, -.39])
        for k, p in ((11, shoulder), (13, elbow), (15, wrist), (23, [.135*sign, .45, 0.])):
            if k == 23 and not hips:
                continue
            xyz = center+rot @ p
            msg["pose"][k+j] = dict(x=.5+.5625*xyz[0]/xyz[2], y=.5+xyz[1]/xyz[2],
                                    camera_m=xyz.tolist(), model_m=(xyz-center).tolist(),
                                    visibility=1., presence=1., depth_quality=.9)
        root = msg["pose"][15+j]
        for point in msg["hands"][j]["landmarks"]:
            local = rot @ point["model_m"]
            point.update(model_m=local.tolist(), x=root["x"], y=root["y"],
                         camera_m=(root["camera_m"]+local).tolist(), depth_quality=.9)
    return msg


def run(mapper, msg):
    return mapper.process(msg, msg["sample_mono_us"]+22000, "local")


class TorsoTests(unittest.TestCase):
    def test_rigid_motion(self):
        for mode, hips, close in (("torso", True, False), ("torso", False, True),
                                  ("torso", True, True), ("torso_yaw", True, False)):
            m = Mapper(PROFILE)
            m.reference.mode = mode
            samples, wrist, gaps = [], [], []
            for i in range(1, 181):
                f = np.sin(max(i-60, 0)*np.pi/60)
                tilt = f if hips and mode == "torso" else 0.
                result = run(m, motion(i, 30*f, 20*tilt, 12*tilt, hips, close=close))
                if i < 60:
                    continue
                self.assertEqual(result["reference_frame"]["status"],
                                 "FULL" if hips and mode == "torso" else "YAW")
                for state in result["tracking"].values():
                    self.assertTrue(state["arm"] and state["hand"] and state["palm"])
                if close:
                    gaps.append(state["palm_delta_m"])
                samples.append(np.degrees(list(result["positions"].values())))
                wrist.append([s.arm.forward(s.arm.q, s.anatomy.wrist)[0] for s in m.sides.values()])
            drift = np.max(abs(samples-np.asarray(samples[0])))
            mm = np.max(np.linalg.norm(wrist-np.asarray(wrist[0]), axis=2))*1000
            print(mode, "hips", hips, "close", close, "max deviation deg/mm", np.round([drift, mm], 3))
            self.assertLess(drift, 3.)
            self.assertLess(mm, 20.)
            if close:
                self.assertLess(np.max(np.ptp(gaps, axis=0)), .006)

    def test_absolute_and_active_elbow(self):
        m = Mapper(PROFILE)
        for i in range(1, 121):
            result = run(m, motion(i, yaw=30*np.cos(i*.03), pitch=15, bend=min(100., 40.+i*.7)))
            if i == 1:
                self.assertAlmostEqual(result["reference_frame"]["yaw_deg"], 30*np.cos(.03))
        for s in result["tracking"].values():
            self.assertAlmostEqual(s["command_flex_deg"], 100., delta=1.)
        msg = motion(121, yaw=-35, hips=False)
        msg.update(source="uvc", session_id="other")
        self.assertAlmostEqual(run(m, msg)["reference_frame"]["yaw_deg"], -35)
        self.assertEqual(Mapper("config/retarget/gantry.yaml").reference.mode, "camera")

    def test_missing_hips_shoulders_and_prediction(self):
        m = Mapper(PROFILE)
        for i in range(1, 36):
            run(m, motion(i, 0, 18, 8))
        for i in range(36, 56):
            result = run(m, motion(i, i-35, 18, 8, hips=False))
            self.assertEqual(result["reference_frame"]["status"], "YAW")
        np.testing.assert_allclose(m.reference.basis, turn([0., np.radians(20), 0.]) @
                                   turn([0., 0., np.radians(8)]) @ turn([np.radians(18), 0., 0.]), atol=.012)
        for i in range(56, 67):
            msg = motion(i, 20)
            msg["pose"][11]["visibility"] = 0.
            out = run(m, msg)
            if i == 56:
                self.assertEqual(out["reference_frame"]["status"], "PREDICT")
            if i > 60:
                self.assertEqual(out["reference_frame"]["status"], "HOLD")
                self.assertTrue(out["tracking"]["right"]["hand"])
                self.assertFalse(out["tracking"]["right"]["arm"])
        for i in range(67, 101):
            old = m.reference.basis.copy()
            out = run(m, motion(i, -30))
            cosine = (np.trace(old.T @ m.reference.basis)-1)/2
            self.assertLess(np.degrees(np.arccos(np.clip(cosine,-1,1))), 5.34)
        self.assertTrue(out["tracking"]["right"]["arm"])
        self.assertAlmostEqual(out["reference_frame"]["yaw_deg"], -30, delta=.25)

    def test_reject_spike_and_isolated_protraction(self):
        frame = Torso({"mode": "torso"}, .55)
        for i in range(1, 20):
            msg = motion(i)
            if i > 8:
                msg["pose"][11]["camera_m"][2] -= .09
            if i == 18:
                msg["pose"][11]["camera_m"][2] -= .4
            basis, info = frame.update(msg, "camera_m", True)
            self.assertLess(abs(info["yaw_deg"]), .5)
            np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-8)

    def test_axis_selection_and_waist_twist_with_stationary_pelvis(self):
        frame = Torso({"mode": "torso", "compensate_roll": False}, .55)
        _, info = frame.update(motion(1, 15, 22, 12), "camera_m", True)
        np.testing.assert_allclose([info[k+"_deg"] for k in ("yaw", "pitch", "roll")],
                                   [15., 22., 0.], atol=1e-6)
        frame.reset()
        for i in range(1, 31):
            msg = motion(i, yaw=i)
            msg["pose"][23:25] = motion(i)["pose"][23:25]
            _, info = frame.update(msg, "camera_m", True)
        self.assertAlmostEqual(info["yaw_deg"], 30, delta=.5)
