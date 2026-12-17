"""Synthetic camera observations, including a wrist in front of its own elbow."""
import unittest

import numpy as np

from nodes.retarget.demo import skeleton
from nodes.retarget.mapper import Mapper
from nodes.retarget.reconstruction import ArmFit, fit_elbow
from nodes.zed2i.calibration import Calibration, guide

PROFILE = "config/retarget/aviator.yaml"


def camera(i, pose="straight"):
    msg = skeleton(i, 1000000+i*33333, "local")
    msg.update(hands=[], intrinsics=dict(fx=720, fy=720, cx=640, cy=360))
    for k, sign in enumerate([1., -1.]):
        s = np.array([sign*.2, 0., 1.5])
        e = s+[sign*.3, 0, 0]
        w = e+dict(straight=[sign*.25, 0, 0], bent=[0, -.25, 0], forward=[0, 0, -.25])[pose]
        for idx, p in zip((11, 13, 15), (s, e, w)):
            msg["pose"][idx+k].update(camera_m=p.tolist(), model_m=p.tolist(), depth_quality=.9,
                                      x=.5+720*p[0]/p[2]/1280, y=.5+p[1]/p[2])
    return msg


def run(mapper, msg):
    return mapper.process(msg, msg["sample_mono_us"]+20000, "local")["tracking"]["left"]


def align_other_arm(msg):
    # Single-arm fixtures below translate the left shoulder past the original
    # right shoulder. Keep a frontal, 40 cm shoulder line for the torso solver.
    pose = msg["pose"]
    for field in ("camera_m", "model_m"):
        shift = np.subtract(pose[11][field], pose[12][field]) - [.4, 0, 0]
        for j in (12, 14, 16):
            x, y, z = pose[j][field] = pose[j][field] + shift
            if field == "camera_m":
                pose[j].update(x=.5+.5625*x/z, y=.5+y/z)


class ReconstructionTests(unittest.TestCase):
    def test_hand_anchor_after_torso_gap(self):
        mapper = Mapper(PROFILE)
        for i in range(1, 24):
            run(mapper, camera(i, "bent"))
        fit = mapper.skeleton.arms["left"].fit
        msg = camera(29, "bent")
        pose = msg["pose"]
        hand = skeleton(29, msg["sample_mono_us"], "local")["hands"][0]
        hand["landmarks"][0].update({k: pose[15][k] for k in ("x", "y", "camera_m", "depth_quality")})
        msg["hands"] = [hand]
        # The hand is still observed, but the pose model now puts the
        # wrist below the elbow and the elbow has no usable depth.
        pose[13]["camera_m"] = None
        pose[15]["model_m"] = [.5, .25, 1.5]
        pose[15]["camera_m"] = [.5, .25, 1.5]
        pose[15]["y"] += .07
        self.assertIsNone(fit.predict(msg["sample_mono_us"]))
        state = run(mapper, msg)
        self.assertEqual(state["wrist_source"], "hand_anchor")
        self.assertEqual(state["fit"], "REBUILT")
        np.testing.assert_allclose(state["body_m"][0], [.3, -.25, 0], atol=.001)
        # The same pixels on an unrelated depth layer must not take over.
        hand["landmarks"][0]["camera_m"] = [.5, -.25, 1.]
        msg["sequence"] += 1
        msg["sample_mono_us"] += 33333
        self.assertNotEqual(run(mapper, msg)["wrist_source"], "hand_anchor")

    def test_rest_noise_and_moving_response(self):
        # Identical noisy input for the nominal and adaptive One Euro filter.
        # Isolate the arm solver from hand association and the palm target.
        metrics = []
        for adaptive in (False, True):
            m = Mapper(PROFILE)
            side = m.sides["left"]
            # Measure One Euro itself before the downstream stillness gate.
            m.skeleton.arms["left"].still.radius = 0.
            if not adaptive:
                m.skeleton.arms["left"].body_filter.response = (1., 1.)
            rng = np.random.default_rng(887)
            samples = []
            for i in range(1, 301):
                msg = camera(i, "bent")
                msg["arm_lengths_m"] = {"left": [.318, .265]}
                bend = 90+35*np.sin(max(0, i-150)*np.pi/30)
                angle = np.radians(bend)
                wrist = [.25*np.cos(angle), 0., 1.6-.25*np.sin(angle)]
                for j, point in enumerate(([-.3, 0., 1.6], [0., 0., 1.6], wrist)):
                    p = point + rng.normal(0., [.002, .002, .006])
                    msg["pose"][11+2*j].update(x=.5+.5625*p[0]/p[2], y=.5+p[1]/p[2],
                                                camera_m=p, model_m=point+rng.normal(0., .008, 3),
                                                depth_quality=.8)
                align_other_arm(msg)
                state = run(m, msg)
                if i > 60:
                    samples.append([bend, state["target_flex_deg"], *np.degrees(side.arm.q)])
            samples = np.array(samples)
            rest, moving = samples[:89], samples[90:]
            phase = np.exp(1j*np.pi*np.arange(len(moving))/30)
            response = phase @ (moving[:, :2]-90.)
            metrics.append([np.sqrt(np.var(rest[:, 2:], axis=0).mean()),
                            np.mean(abs(moving[:, 0]-moving[:, 1])),
                            np.angle(response[1]/response[0])*1000/np.pi])
        print("Joint RMS std (deg), moving MAE (deg), lag (ms)", np.round(metrics, 3))
        self.assertLess(metrics[1][0], .85*metrics[0][0])
        self.assertLess(metrics[1][1], metrics[0][1]+.3)
        self.assertLess(metrics[1][2], metrics[0][2]+5)

    def test_visible_pose_unchanged_by_length_bias(self):
        # Foreshortening alone must not cause a valid stereo observation
        # to be replaced. Include the old depth-quality switching point.
        guided, auto, direct = [Mapper(PROFILE) for _ in range(3)]
        direct.skeleton.arms["left"].reconstruct = False
        rng = np.random.default_rng(121)
        for i in range(1, 121):
            msg = camera(i)
            pts = ([-.30, 0., 1.6], [0., 0., 1.6], [0., 0., 1.35]) if i > 60 else (
                [0., 0., 1.6], [0., 0., 1.3], [0., 0., 1.05])
            msg["session_id"] = "bent" if i > 60 else "straight"
            for j, point in enumerate(pts):
                p = point + rng.normal(0., [.002, .002, .006])
                msg["pose"][11+2*j].update(x=.5+.5625*p[0]/p[2], y=.5+p[1]/p[2],
                                            camera_m=p, model_m=point+rng.normal(0., .008, 3),
                                            depth_quality=.46 if i % 2 else .44)
            align_other_arm(msg)
            raw = run(direct, msg)
            auto_state = run(auto, msg)
            msg["arm_lengths_m"] = {"left": [.318, .265]}
            calibrated = run(guided, msg)
            for m, state in ((guided, calibrated), (auto, auto_state)):
                self.assertEqual(state["fit"], "RAW")
                np.testing.assert_allclose(m.sides["left"].arm.q, direct.sides["left"].arm.q)
                self.assertEqual(state["arm"], raw["arm"])
            if 20 <= i <= 60:
                self.assertEqual(calibrated["target_flex_deg"], 0.)
            if i > 90:
                self.assertLess(abs(calibrated["target_flex_deg"]-90), 3.)

    def test_guided_lengths_checked_against_clean_frames(self):
        mapper = Mapper(PROFILE)
        for i in range(1, 31):
            msg = camera(i, "bent")
            msg["arm_lengths_m"] = {"left": [.36, .30]}
            state = run(mapper, msg)
        self.assertEqual(state["calibration"], "AUTO_OVERRIDE")
        np.testing.assert_allclose(state["lengths_m"], [.30, .25])

    def test_reject_distance_only_bend_near_extension(self):
        m = Mapper(PROFILE)
        for i in range(1, 15):
            msg = camera(i)
            msg["arm_lengths_m"] = {"left": [.33, .275]}
            for j, z in enumerate((1.6, 1.3, 1.05)):
                p = msg["pose"][11+2*j]
                p.update(x=.5, y=.5, model_m=[0., 0., z],
                         camera_m=[0., 0., 1.05 if j == 1 and i > 5 else z])
            state = run(m, msg)
            self.assertEqual(state["fit"], "RAW")
            if i > 5:
                self.assertEqual(state["target_flex_deg"], 0.)

    def test_calibration_guide(self):
        cal = Calibration(True)
        for i in range(1, 35):
            msg = camera(i, "bent")
            cal.update(msg["pose"], 16/9, msg["sample_mono_us"])
        self.assertEqual(cal.stage, 0)
        for i in range(35, 105):
            msg = camera(i, "straight" if i < 70 else "bent")
            cal.update(msg["pose"], 16/9, msg["sample_mono_us"])
        self.assertEqual(cal.stage, 2)
        for lengths in cal.lengths.values():
            np.testing.assert_allclose(lengths, [.30, .25])
        image = np.zeros((360, 640, 3), np.uint8)
        self.assertGreater(guide(image, cal).mean(), 20)
        m = Mapper(PROFILE)
        for i in range(1, 10):
            msg = camera(i)
            msg["arm_lengths_m"] = cal.lengths
            state = run(m, msg)
        self.assertEqual(state["calibration"], "GUIDED")
        self.assertEqual(state["target_flex_deg"], 0.)

    def test_bad_calibration(self):
        cal = Calibration(True)
        for i in range(1, 50):
            msg = camera(i)
            msg["pose"][13]["depth_quality"] = .01
            cal.update(msg["pose"], 16/9, msg["sample_mono_us"])
        self.assertEqual(cal.stage, 0)
        self.assertIsNone(cal.lengths)

    def test_auto_occlusion_timeout_and_recovery(self):
        m = Mapper(PROFILE)
        for i in range(1, 21):
            good = camera(i, "bent")
            state = run(m, good)
        self.assertEqual(state["calibration"], "AUTO")
        for i in range(21, 29):
            msg = camera(i, "bent")
            msg["pose"][13] = {}
            state = run(m, msg)
            if i <= 24:
                self.assertTrue(state["arm"])
                self.assertEqual(state["fit"], "PREDICTED")
                self.assertEqual(state["arm_sample_us"], good["sample_mono_us"])
            else:
                self.assertFalse(state["arm"])
        for i in range(29, 32):
            state = run(m, camera(i, "bent"))
        self.assertTrue(state["arm"])
        self.assertAlmostEqual(state["target_flex_deg"], 90, places=4)
        msg = camera(32, "bent")
        msg.update(session_id="new")
        msg["pose"][13] = {}
        self.assertFalse(run(m, msg)["arm"])

    def test_overlap_bad_elbow_and_no_history(self):
        m = Mapper(PROFILE)
        for i in range(1, 16):
            msg = camera(i, "forward")
            msg["arm_lengths_m"] = {"left": [.3, .25]}
            state = run(m, msg)
        msg = camera(16, "forward")
        msg["arm_lengths_m"] = {"left": [.3, .25]}
        msg["pose"][13]["camera_m"] = msg["pose"][15]["camera_m"]
        msg["pose"][13]["x"] = msg["pose"][15]["x"]
        state = run(m, msg)
        self.assertTrue(state["arm"])
        self.assertEqual(state["fit"], "REBUILT")
        wrist, elbow = m.skeleton.arms["left"].fit.body
        self.assertLess(np.linalg.norm(elbow-[.3, 0., 0.]), .002)
        self.assertAlmostEqual(np.linalg.norm(wrist-elbow), .25)
        self.assertEqual(state["projection_weight"][1], 0.)
        msg["pose"][13]["visibility"] = .1
        self.assertFalse(run(Mapper(PROFILE), msg)["arm"])

    def test_geometric_limits_and_prediction(self):
        self.assertIsNone(fit_elbow([.30, .25], np.ones(3), None, None, None, 0., None))
        fit = ArmFit()
        fit.accept(np.array([[.4, .1, 0], [.2, .1, 0]]), 1000000)
        fit.accept(np.array([[.42, .1, 0], [.22, .1, 0]]), 1050000)
        x = [fit.predict(1050000+i)[1, 0] for i in (20000, 80000, 140000)]
        self.assertGreater(x[2], x[1])
        self.assertLess(x[2]-x[1], x[1]-x[0])
        self.assertIsNone(fit.predict(1200000))

    def test_noisy_forearm_overlap(self):
        # Known 90-degree elbow. The depth sampler starts returning the
        # foreground wrist for the hidden elbow after 30 frames.
        errors = []
        for enabled in (False, True):
            m = Mapper(PROFILE)
            side = m.skeleton.arms["left"]
            side.reconstruct = enabled
            rng = np.random.default_rng(120)
            samples = []
            for i in range(1, 161):
                msg = camera(i, "forward")
                msg["arm_lengths_m"] = {"left": [.3, .25]}
                for j, xyz in enumerate(([-.30, 0, 1.5], [0, 0, 1.5], [0, 0, 1.25])):
                    optical = xyz + rng.normal(0., .003, 3)
                    model = xyz + rng.normal(0., .01, 3)
                    if j == 1:
                        model[2] += .075+rng.normal(0, .015)
                        if i > 30:
                            optical[2] -= .25
                    msg["pose"][11+2*j].update(x=.5+720*optical[0]/optical[2]/1280, y=.5,
                                                camera_m=optical, model_m=model)
                align_other_arm(msg)
                state = run(m, msg)
                if i > 40:
                    self.assertTrue(state["arm"])
                    samples.append([1000*np.linalg.norm(side.last[1]-[.3, 0, 0]),
                                    abs(state["target_flex_deg"]-90.)])
            errors.append(np.percentile(samples, [50, 95], axis=0))
        print("Elbow mm / flexion deg, median and p95, off/on", np.round(errors, 2))
        self.assertTrue(np.all(errors[1] < .4*errors[0]))

    def test_one_collapsed_finger(self):
        m = Mapper(PROFILE)
        for i in range(1, 18):
            run(m, skeleton(i, 1000000+i*33333, "local"))
        hand = m.sides["left"].hand
        before = hand.q.copy()
        for i in range(18, 70):
            msg = skeleton(i, 1000000+i*33333, "local")
            pts = msg["hands"][0]["landmarks"]
            pts[8] = pts[7]
            state = run(m, msg)
            self.assertEqual(state["held_features"], ["index"])
            self.assertTrue(state["hand"])
        self.assertEqual(hand.q[hand.features.index("index")], before[hand.features.index("index")])
        self.assertGreater(max(abs(hand.q-before)), .3)

    def test_conflicting_depth_does_not_reverse_the_arm(self):
        m = Mapper(PROFILE)
        for i in range(1, 31):
            run(m, camera(i, "bent"))
        original = m.sides["left"].arm.q.copy()
        for i in range(31, 121):
            msg = camera(i, "bent")
            # A plausible length, but the stereo upper arm points backwards.
            for j in (13, 15):
                msg["pose"][j]["camera_m"][0] -= .6
            state = run(m, msg)
            self.assertEqual(state["depth_rejection"], "DIRECTION_CONFLICT")
            self.assertTrue(state["arm"])
        np.testing.assert_allclose(m.sides["left"].arm.q, original, atol=.002)
        self.assertEqual(run(m, camera(121, "bent"))["source"], "DEPTH")

    def test_confirm_large_motion_and_bound_shoulder_travel(self):
        m = Mapper(PROFILE)
        q = []
        for i in range(1, 105):
            msg = camera(i, "bent")
            if i > 35:
                for j in (13, 15):
                    for key in ("camera_m", "model_m"):
                        msg["pose"][j][key][0] -= .6
            state = run(m, msg)
            q.append(np.degrees(m.sides["left"].arm.q[:3]))
            if 36 <= i <= 38:
                self.assertEqual(state["reason"], "POSE_CONFLICT")
        self.assertTrue(state["arm"])
        self.assertGreater(np.max(abs(q[-1]-q[34])), 30)
        step = abs(np.diff(q, axis=0))
        self.assertLessEqual(step.max(), 6.00001)
        for j in range(len(step)-15):
            self.assertLessEqual(step[j:j+15].sum(axis=0).max(), 60.001)

    def test_bimanual_approach_and_release(self):
        from nodes.retarget.human import palm
        # Logged joint targets at 19.13 s. The original human palm depths
        # were not recorded, so supply a known signed 12 cm gap.
        commands = [[-1.13922, 1.256802, -.493834, 1.449123, -1.37275, -.050888, .337509],
                    [1.235061, 1.269932, .301331, 1.629999, 1.47833, -.149283, -.383227]]
        m = Mapper(PROFILE)
        msg = skeleton(1, 1000000, "local")
        for j, side in enumerate(m.sides.values()):
            q = np.array(commands[j])
            side.arm.q = q
            w, r, e, _ = side.arm.forward(q, side.anatomy.wrist)
            shoulder = np.array([.18*(-1)**j, 0., 1.65])
            for k, p in zip((11, 13, 15), (side.anatomy.shoulder, e, w)):
                p = shoulder + (p-side.anatomy.shoulder) @ side.rotation
                msg["pose"][k+j].update(model_m=p, camera_m=p, depth_quality=.95)
            pts = msg["hands"][j]["landmarks"]
            target = side.rotation.T @ r @ side.palm
            rot = target @ palm(pts)[0].T
            for pt in pts:
                pt["model_m"] = rot @ pt["model_m"]
            pts[0].update(camera_m=np.array([.06*(-1)**j, 0., 1.1])-.048*target[:, 1], depth_quality=.9)
        def gap():
            p = []
            for j, side in enumerate(m.sides.values()):
                w, r, _, _ = side.arm.forward(side.arm.q, side.anatomy.wrist)
                p.append(w+r@m.pair.offsets[j])
            return p[0]-p[1]
        self.assertLess(gap()[1], -.20)
        for i in range(1, 91):
            msg.update(sequence=i, sample_mono_us=1000000+i*33333)
            if i == 61:
                msg["hands"] = msg["hands"][:1]
            state = run(m, msg)
            if i == 60:
                self.assertEqual(state["pair_weight"], 1.)
                np.testing.assert_allclose(gap(), [0., .12, 0.], atol=.01)
        self.assertEqual(state["pair_weight"], 0.)
        self.assertTrue(state["wrist_clearance"])
        np.testing.assert_allclose(m.pair.shift, 0., atol=1e-6)
        self.assertTrue(state["arm"] and state["hand"])
