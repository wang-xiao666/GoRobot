"""Offline retargeting regression on unrelated kinematic structures."""
from pathlib import Path
import tempfile
import unittest

import mujoco as mj
import numpy as np
import yaml

from nodes.retarget.demo import skeleton
from nodes.retarget.kinematics import Arm, Tree, rotation
from nodes.retarget.mapper import Mapper

AVIATOR = Path("config/retarget/aviator.yaml")
GANTRY = Path("config/retarget/gantry.yaml")


def frame(i):
    return skeleton(i, 1000000 + i*33333, "local")


def process(m, msg):
    return m.process(msg, msg["sample_mono_us"] + 25000, "local")


class RetargetTests(unittest.TestCase):
    def test_wrist_recovers_from_stop_and_respects_pi_cut(self):
        for side in Mapper(AVIATOR).sides.values():
            arm, an, ik = side.arm, side.anatomy, side.shoulder_ik
            fixed = arm.q[:4].copy()
            for start, target in [([-178, 60, 60], [42, 0, 35]),
                                  ([177, 0, 0], [-177, 0, 0])]:
                arm.q[4:] = np.radians(start)
                desired = arm.q.copy()
                desired[4:] = np.radians(target)
                goal, rotation, elbow, _ = arm.forward(desired, an.wrist)
                ik.reset()
                for _ in range(75):
                    state = {}
                    ik.solve(arm, goal, rotation, elbow, 1/30, side.weights,
                             (an.index, fixed[3]), state)
                    self.assertLessEqual(state["max_step_deg"], 6.00001)
                    result = arm.forward(arm.q, an.wrist)[1]
                    error = np.degrees(np.arccos(np.clip((np.trace(rotation @ result.T)-1)/2, -1, 1)))
                    self.assertAlmostEqual(state["palm_error_deg"], error, delta=.001)
                    if start[0] > 0:
                        self.assertGreater(np.degrees(arm.q[4]), 175)
                np.testing.assert_allclose(arm.q[:4], fixed, atol=1e-6)
                self.assertLess(error, 6 if start[0] > 0 else .1)

    def test_palm_depth_requires_consistent_observations(self):
        from nodes.retarget.fusion import PalmDirection
        direction = PalmDirection()
        camera = frame(1)
        camera["intrinsics"] = dict(fx=700., fy=700., cx=640., cy=360.)
        pts = camera["hands"][0]["landmarks"]
        for index, x in zip([0, 5, 9, 13, 17], [0., .03, .01, -.01, -.03]):
            pts[index].update(camera_m=[x, 0., 1. if not index else .93],
                              x=.5+x, y=.5, depth_quality=.8)
        # Local model points away, but all four knuckles are nearer than the wrist.
        original = np.eye(3)[:, [0, 2, 1]] * [1, 1, -1]
        for i in range(1, 4):
            corrected, used = direction.update(original, pts, i*33333, camera)
            self.assertEqual(used, "DEPTH_SIGN" if i == 3 else None)
        np.testing.assert_allclose(corrected[:, 1], [0, 0, -1], atol=1e-6)
        self.assertAlmostEqual(np.linalg.det(corrected), 1.)
        pts[5]["camera_m"][2] = 1.3
        self.assertFalse(direction.update(original, pts, 230000, camera)[1])
        # A hand pointing along the camera ray still has an observable
        # left/right order, independent of whether its depth was accepted.
        inverted = corrected * [-1, 1, -1]
        actual, used = direction.update(inverted, pts, 260000, camera)
        self.assertEqual(used, "IMAGE_ORDER")
        np.testing.assert_allclose(actual, corrected, atol=1e-6)

    def test_multiview_wrist_excludes_single_hand_shift(self):
        from nodes.retarget.human import observations
        msg = frame(1)
        msg["multiview"] = {"sources": {"15": "MULTI"}}
        msg["hands"][0]["landmarks"][0].update(camera_m=[.35, .04, 1.05], depth_quality=.9)
        obs = observations(msg, "camera_m", .55)[0]["left"]
        self.assertEqual(obs.wrist_source, "multiview")
        self.assertAlmostEqual(obs.body[0, 0], .1)

    def test_shoulder_sweep_and_wrist_independence(self):
        x, y, z = np.eye(3)
        for name, side in Mapper(AVIATOR).sides.items():
            sign = 1 if name == "left" else -1
            for sweep in (True, False):
                joints, errors = [], []
                for i in range(240):
                    t = max(i-60, 0)
                    theta = np.radians(120)*np.sin(np.pi*min(t, 150)/150)
                    upper = sign*y*np.sin(theta)-z*np.cos(theta) if sweep else x
                    palm = None if sweep else rotation([np.radians(150)*np.sin(.05*t), 0, 0])
                    body = np.array([.3*upper+.26*x, .3*upper]) @ side.rotation
                    state = {}
                    side.solve(body, 0., palm, 1/30, state)
                    if i >= 60:
                        joints.append(np.degrees(side.arm.q.copy()))
                        errors.append(state["shoulder_error_deg"])
                spans = np.ptp(joints, axis=0)
                if sweep:
                    self.assertGreater(spans[1], 115)
                    self.assertLess(max(spans[0], spans[2]), 25)
                    self.assertLess(max(errors), 4.)
                else:
                    self.assertLess(max(spans[:4]), .01)
                    self.assertGreater(max(spans[4:]), 45)

    def test_singular_hold_and_slow_frames(self):
        side = Mapper(AVIATOR).sides["left"]
        rng = np.random.default_rng(17)
        q = []
        for i in range(240):
            direction = np.array([0., 1., 0.]) + rng.normal(0., .01, 3)
            body = np.outer([.55, .3], direction) @ side.rotation
            state = {}
            old = side.arm.q.copy()
            side.solve(body, 0., np.eye(3), .08, state)
            self.assertLessEqual(np.max(abs(side.arm.q-old)), np.radians(6)+1e-9)
            if i >= 60:
                q.append(side.arm.q.copy())
        self.assertLess(max(np.ptp(q, axis=0)[[0, 2]]), np.radians(4))

    def test_shoulder_branch_recovery_and_angle_wrap(self):
        side = Mapper(AVIATOR).sides["left"]
        arm, an = side.arm, side.anatomy

        def reach(angles, frames):
            pose = arm.q.copy()
            pose[:4] = np.radians(angles)
            wrist, _, elbow, _ = arm.forward(pose, an.wrist)
            body = (np.array([wrist, elbow])-an.shoulder) @ side.rotation
            state = {}
            for _ in range(frames):
                side.solve(body, 0., None, 1/30, state)
            return state["wrist_error_m"]

        # An equivalent roll just beyond the hard stop should stay near
        # that stop, rather than moving nearly a full turn to the other end.
        reach([-50, 70, -175, 95], 60)
        for roll in (-179, 179, 178, -178):
            self.assertLess(reach([-50, 70, roll, 95], 15), .025)
            self.assertLess(arm.q[2], np.radians(-170))
        # A side raise followed by forward reach can strand the local
        # solver at a stop. Verify recovery for a range of reachable poses.
        rng = np.random.default_rng(5)
        for angles in rng.uniform([-130, 1, -165, 10], [20, 115, 15, 140], (60, 4)):
            self.assertLess(reach(angles, 60), .1, angles)

    def test_shoulder_depth_spike_and_recovery(self):
        mapper = Mapper(AVIATOR)
        for i in range(1, 15):
            process(mapper, frame(i))
        before = mapper.sides["left"].arm.q.copy()
        for i in (15, 16):
            msg = frame(i)
            msg["pose"][11]["camera_m"][2] += .14
            state = process(mapper, msg)["tracking"]["left"]
            if i == 15:
                self.assertEqual(state["reason"], "SHOULDER_JUMP")
                self.assertTrue(state["hand"] and not state["arm"])
                np.testing.assert_array_equal(mapper.sides["left"].arm.q, before)
            else:
                self.assertTrue(state["arm"])
        for i in range(30, 35):
            msg = frame(i)
            msg["session_id"] = "reacquired"
            old = mapper.sides["left"].arm.q.copy()
            state = process(mapper, msg)["tracking"]["left"]
            self.assertLessEqual(max(abs(mapper.sides["left"].arm.q-old)), np.radians(6)+1e-9)
        self.assertTrue(state["arm"])

    def test_hands_without_arms_and_identity_expiration(self):
        m = Mapper(AVIATOR)
        f = frame(1)
        f["pose"] = []
        self.assertFalse(process(m, f)["valid"])
        for i in range(2, 20):
            msg = frame(i)
            for hand in msg["hands"]:
                hand["score"] = .51
            msg["pose"][13]["visibility"] = .1
            msg["pose"][14]["visibility"] = .1
            if i > 5:
                msg["pose"] = []
                msg["hands"].reverse()
            out = process(m, msg)
            if i >= 3:
                self.assertTrue(out["valid"])
                for state in out["tracking"].values():
                    self.assertTrue(state["hand"])
                    self.assertFalse(state["arm"])
                    self.assertFalse(state["palm"])
                    self.assertEqual(state["arm_sample_us"], 0)
                    self.assertEqual(state["hand_sample_us"], msg["sample_mono_us"])
        for i in range(20, 30):
            msg = frame(i)
            msg["hands"] = msg["pose"] = []
            msg["valid"] = False
            self.assertFalse(process(m, msg)["valid"])
        msg = frame(30)
        msg["pose"] = []
        self.assertFalse(process(m, msg)["valid"])

    def test_mixed_inputs_and_whole_chain_fallback(self):
        m = Mapper(AVIATOR)
        for i in range(1, 9):
            msg = frame(i)
            for p in msg["pose"][11:17]:
                p["depth_quality"] = .9
            process(m, msg)
        msg = frame(9)
        msg["pose"][15]["camera_m"] = None
        msg["hands"].pop()
        state = process(m, msg)["tracking"]
        self.assertTrue(state["left"]["arm"] and state["left"]["hand"])
        self.assertEqual(state["left"]["source"], "MODEL")
        self.assertEqual(state["right"]["source"], "DEPTH")
        self.assertTrue(state["right"]["arm"] and not state["right"]["hand"])
        msg = frame(10)
        msg["pose"][15]["camera_m"] = [.3, .04, .76]
        state = process(m, msg)["tracking"]["left"]
        self.assertEqual(state["depth_rejection"], "LIMB_LENGTH")
        self.assertEqual(state["source"], "MODEL")
        msg = frame(11)
        msg["pose"][15]["depth_quality"] = .5
        self.assertEqual(process(m, msg)["tracking"]["left"]["source"], "FUSED")

    def test_depth_wrist_replacement_and_transition(self):
        m = Mapper(AVIATOR)
        for i in range(1, 6):
            msg = frame(i)
            msg["hands"][0]["landmarks"][0].update(camera_m=[.3, .04, 1.05], depth_quality=.8)
            msg["pose"][15]["camera_m"] = None
            t = process(m, msg)["tracking"]["left"]
        self.assertEqual(t["wrist_source"], "hand_depth")
        self.assertEqual(t["source"], "DEPTH")
        self.assertTrue(t["arm"])
        # A uniform origin change must vanish. A difference in direction
        # between two estimates must blend without retriggering calibration.
        for i in range(6, 16):
            msg = frame(i)
            msg["pose"][15]["camera_m"] = None
            for k in (11, 13, 15):
                msg["pose"][k]["model_m"] = np.array(msg["pose"][k]["model_m"]) + [0., 1., -1.]
            msg["pose"][15]["model_m"][0] += .21
            state = process(m, msg)["tracking"]["left"]
            self.assertEqual(state["source"], "MODEL")
            self.assertTrue(state["arm"])

    def test_session_does_not_transfer_handedness(self):
        m = Mapper(AVIATOR)
        for i in range(1, 6):
            process(m, frame(i))
        msg = frame(6)
        msg.update(pose=[], session_id="new")
        self.assertFalse(process(m, msg)["valid"])

    def test_fixed_angle_and_noise(self):
        from nodes.retarget.filters import OneEuro
        rng = np.random.default_rng(10)
        f = OneEuro([1.5, 2])
        raw = .3 + rng.normal(0, .014, 300)
        samples = [f.update(x, i*33333) for i, x in enumerate(raw)]
        self.assertLess(np.std(samples[30:]), .6*np.std(raw[30:]))
        self.assertGreater(f.update(1., 300*33333), .58)
        self.assertEqual(f.update(.5, 320*33333), .5)

    def test_monocular_extension_is_direction_and_source_specific(self):
        for mode, source, bend, expected in (("along", "uvc", 23, 0),
                                             ("along", "zed2i", 23, 23*11/12),
                                             ("across", "uvc", 23, 0),
                                             ("along", "uvc", 90, 90)):
            mapper = Mapper(AVIATOR)
            for i in range(1, 5):
                msg = frame(i)
                msg.update(source=source, hands=[])
                upper = np.array([0., 0., -1.]) if mode == "along" else np.array([1., 0., 0.])
                lower = rotation([0, np.radians(bend), 0]) @ upper
                p = np.array([0., 0., 1.5])
                for j, point in zip((11, 13, 15), (p, p+.30*upper, p+.30*upper+.25*lower)):
                    msg["pose"][j].update(x=.5+.5*point[0], y=.5, model_m=point, camera_m=point)
                result = process(mapper, msg)
            self.assertAlmostEqual(result["tracking"]["left"]["target_flex_deg"], expected, places=4)

    def test_absolute_flexion_from_first_pose_and_after_restart(self):
        mapper = Mapper(AVIATOR)
        for seq in range(1, 151):
            bend = (0, 90, 0)[(seq-1)//50]
            msg = frame(seq)
            msg["session_id"] = str((seq-1)//50)
            for i, sign in enumerate((1, -1)):
                # Vary human segment lengths. Wrist rotation must not move
                # the elbow away from full extension.
                x = sign*.2
                elbow = [x, .3, 1.4] if bend else [x, 0, 1.1]
                wrist = [x, elbow[1], elbow[2]-.22-.04*i]
                for j, p in zip((11, 13, 15), ([x, 0, 1.4], elbow, wrist)):
                    msg["pose"][j+i]["camera_m"] = p
            result = process(mapper, msg)
            if seq % 50:
                continue
            for name, side in mapper.sides.items():
                track = result["tracking"][name]
                self.assertAlmostEqual(track["command_flex_deg"], bend, places=4)
                self.assertLess(track["wrist_error_m"], .01)
                point, _, e, _ = side.arm.forward(side.arm.q, side.anatomy.wrist)
                u, v = e-side.anatomy.shoulder, point-e
                physical = np.arctan2(np.linalg.norm(np.cross(u, v)), u @ v)
                self.assertAlmostEqual(np.degrees(physical), bend, places=4)

    def test_wrist_fusion_and_rejection(self):
        from nodes.retarget.human import observations
        for field in ("model_m", "camera_m"):
            msg = frame(1)
            pt = msg["hands"][0]["landmarks"][0]
            pt["x"] += .015
            wrist = np.array(msg["pose"][15][field])
            pt["camera_m"] = wrist + [.02, 0, 0]
            obs, _ = observations(msg, field, .55)
            self.assertEqual(obs["left"][2], "pose+hand")
            self.assertGreater(obs["left"][0][0, 0], .11)
            pt["x"] += .4
            obs, _ = observations(msg, field, .55)
            self.assertEqual(obs["left"][2], "pose")
            self.assertAlmostEqual(obs["left"][0][0, 0], .1)

    def test_fk_against_mujoco(self):
        mapper = Mapper(AVIATOR)
        model = mj.MjModel.from_xml_path("models/mjcf/aviator.xml")
        d = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, d, model.key("aviator_home").id)
        mj.mj_forward(model, d)
        for name, side in mapper.sides.items():
            a = side.arm
            np.testing.assert_allclose(a.q, [d.joint(n).qpos[0] for n in a.names])
            body = d.body(name[0] + "_base_link")
            p, r, _, _ = a.forward(a.q)
            np.testing.assert_allclose(p, body.xpos, atol=4e-5)
            np.testing.assert_allclose(r, body.xmat.reshape(3, 3), atol=1.1e-4)

    def test_jacobian(self):
        for profile in (AVIATOR, GANTRY):
            arm = Mapper(profile).sides["left"].arm
            p, r, e, jac = arm.forward(arm.q)
            for i, dq in enumerate(np.eye(len(arm.q))):
                eps = 1e-6
                p1, r1, e1, _ = arm.forward(arm.q + eps*dq)
                dr = (r1-r) @ r.T / eps
                np.testing.assert_allclose(jac[:3, i], (p1-p)/eps, atol=1e-6)
                np.testing.assert_allclose(jac[3:6, i], [dr[2, 1], dr[0, 2], dr[1, 0]], atol=1e-6)
                if e is not None:
                    np.testing.assert_allclose(jac[6:, i], (e1-e)/eps, atol=1e-6)

    def test_limits_and_recursive_mimic(self):
        m = Mapper(AVIATOR)
        for i in range(1, 100):
            drives = [d for s in m.sides.values() for d in (s.arm, s.hand)]
            before = [d.q.copy() for d in drives]
            out = process(m, frame(i))
            self.assertEqual(len(out["positions"]), 26)
            self.assertEqual(len(out["mimic"]), 12)
            for old, d in zip(before, drives):
                self.assertTrue(np.all(abs(d.q-old) <= d.speed*.033333 + 1e-10))
                self.assertTrue(np.all((d.low <= d.q) & (d.q <= d.high)))
            self.assertAlmostEqual(out["mimic"]["left_thumb_4_joint"],
                                   out["positions"]["left_thumb_2_joint"]*.8392*.891)
        self.assertLess(out["tracking"]["left"]["wrist_error_m"], .01)
        self.assertGreater(out["positions"]["left_index_1_joint"], .5)

    def test_separate_urdf_and_inverted_gripper(self):
        m = Mapper(GANTRY)
        for i in range(1, 76):
            out = process(m, frame(i))
        # Hold the final absolute pose while the adaptive filter settles.
        for seq in range(76, 106):
            msg = frame(75)
            msg.update(sequence=seq, sample_mono_us=frame(seq)["sample_mono_us"])
            out = process(m, msg)
        self.assertEqual(len(out["positions"]), 14)
        self.assertGreater(out["positions"]["L_cross"], .045)
        self.assertLess(out["positions"]["R_cross"], -.025)
        # Fixed robot origin plus 0.7 times the absolute shoulder-to-wrist height.
        self.assertAlmostEqual(out["positions"]["L_lift"], .075 - .7 * .03, delta=.001)
        self.assertLess(out["positions"]["L_jaw"], .005)
        self.assertAlmostEqual(out["mimic"]["L_follower"], -out["positions"]["L_jaw"])
        self.assertAlmostEqual(m.sides["left"].hand.speed[0], .05)

    def test_four_manufacturer_files_match_combined(self):
        combined = Mapper(AVIATOR)
        cfg = yaml.safe_load(AVIATOR.read_text())
        del cfg["urdf"]
        root = Path("models/urdf").resolve()
        for side, label, sign in (("left", "L", -1), ("right", "R", 1)):
            part = cfg["sides"][side]
            arm = f"AR5-5_07{label}-W4C4A2"
            mount = rotation([sign*1.5707, 1.5708, 0])
            part["arm"].update(urdf=str(root / f"{arm}.urdf"), base="world", tip=arm+"_flan_link",
                               camera_to_base=(mount.T @ cfg["camera_to_base"]).tolist(),
                               tool_xyz=[0, 0, .012], tool_rpy=[0, 0, -sign*1.5708])
            part["hand"]["urdf"] = str(root / f"RH56E2_{label}.urdf")
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "separate.yaml"
            file.write_text(yaml.safe_dump(cfg))
            split = Mapper(file)
        for i in range(1, 51):
            expected = process(combined, frame(i))["positions"]
            actual = process(split, frame(i))["positions"]
            self.assertEqual(expected.keys(), actual.keys())
            for name, value in expected.items():
                self.assertAlmostEqual(value, actual[name], places=5, msg=name)

    def test_orientation_and_hand_association(self):
        m = Mapper(GANTRY)
        for i in range(1, 45):
            msg = frame(i)
            msg["pose"] = frame(1)["pose"]
            hands = frame(1)["hands"]
            if i > 10:
                for p in hands[0]["landmarks"]:
                    p["model_m"] = rotation([0, 0, .4]) @ p["model_m"]
            msg["hands"] = hands[::-1]
            out = process(m, msg)
        self.assertAlmostEqual(out["positions"]["L_roll"], -.4, places=3)
        self.assertAlmostEqual(out["positions"]["R_roll"], 0., places=5)
        msg = frame(45)
        msg["pose"][16]["x"] = msg["pose"][15]["x"]
        out = process(m, msg)
        self.assertTrue(all(not v["hand"] for v in out["tracking"].values()))

    def test_stale_missing_and_reacquisition(self):
        m = Mapper(AVIATOR)
        m.fallback = False  # Exercise strict depth mode, including rejection of missing wrists.
        for i in range(1, 10):
            out = process(m, frame(i))
        self.assertTrue(out["valid"])
        self.assertIsNone(process(m, frame(9)))
        msg = frame(10)
        self.assertIsNone(m.process(msg, msg["sample_mono_us"] + 200000, "local"))
        self.assertIsNone(m.process(msg, msg["sample_mono_us"], "other"))
        msg["pose"][15]["camera_m"] = None
        out = process(m, msg)
        self.assertFalse(out["tracking"]["left"]["arm"])
        self.assertTrue(out["tracking"]["right"]["arm"])
        msg = frame(11)
        msg["pose"][15]["camera_m"][0] += .2
        self.assertEqual(process(m, msg)["tracking"]["left"]["status"], "OUTLIER")
        for i in range(12, 20):
            msg = frame(i)
            msg["pose"][11]["visibility"] = .1
            out = process(m, msg)
            self.assertFalse(out["tracking"]["left"]["arm"])
        out = process(m, frame(20))
        self.assertEqual(out["tracking"]["left"]["status"], "CALIBRATING")
        self.assertTrue(out["tracking"]["right"]["arm"])
        msg = frame(21)
        msg["session_id"] = "restart"
        self.assertFalse(process(m, msg)["valid"])
        self.assertFalse(process(m, frame(50))["valid"])

    def test_fixed_offset_and_invalid_profile(self):
        tree = Tree("models/urdf/aviator.urdf")
        with self.assertRaises(ValueError):
            Arm(tree, dict(base="l_base_link", tip="r_base_link"))
        cfg = yaml.safe_load(GANTRY.read_text())
        for s in cfg["sides"].values():
            for part in ("arm", "hand"):
                s[part]["urdf"] = str((GANTRY.parent / s[part]["urdf"]).resolve())
            s["prefix"] = ""
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "duplicated.yaml"
            file.write_text(yaml.safe_dump(cfg))
            with self.assertRaisesRegex(ValueError, "Duplicate output"):
                Mapper(file)
            del cfg["sides"]["right"]
            del cfg["sides"]["left"]["hand"]
            file.write_text(yaml.safe_dump(cfg))
            m = Mapper(file)
            self.assertEqual(len(process(m, frame(1))["positions"]), 6)


if __name__ == "__main__":
    unittest.main()
