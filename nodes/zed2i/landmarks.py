"""MediaPipe landmarks and depth samples in the rectified left optical frame."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

MODELS = Path(__file__).resolve().parents[2] / "models/mediapipe"
vision = mp.tasks.vision


def depth_sample(frame, x, y):
    """Reject scattered or mixed foreground/background depth at silhouettes."""
    if frame.depth is None or not (0 <= x < 1 and 0 <= y < 1):
        return None, 0.
    h, w = frame.depth.shape
    u, v = x*w, y*h
    i, j = int(u), int(v)
    window = np.s_[max(0, j-2):j+3, max(0, i-2):i+3]
    patch = frame.depth[window]
    mask = np.isfinite(patch) & (patch > 0)
    valid = patch[mask]
    if valid.size < max(3, patch.size*.24):
        return None, 0.
    median = float(np.median(valid))
    inliers = abs(valid-median) < max(.025, .03*median)
    if inliers.sum() < max(3, .65*valid.size):
        return None, 0.
    z = float(np.median(valid[inliers]))
    # SDK confidence is a cost (0 is most reliable). Combine it with point
    # support and dispersion, keeping the optical frame for all 3D samples.
    cost = 0.
    if frame.confidence is not None:
        cost = float(np.mean(frame.confidence[window][mask][inliers]))
        if not np.isfinite(cost) or cost >= 95:
            return None, 0.
    spread = float(np.mean(abs(valid[inliers] - z)))
    quality = float(np.sqrt(inliers.sum()/patch.size) * (1 - max(cost, 0)/100)
                    / (1 + spread / (.015*z + .005)))
    k = frame.intrinsics
    return [(u-k["cx"])*z/k["fx"], (v-k["cy"])*z/k["fy"], z], quality


def camera_xyz(frame, x, y):
    return depth_sample(frame, x, y)[0]


def points(frame, normalized, world):
    result = []
    for p, q in zip(normalized, world, strict=True):
        xyz, quality = depth_sample(frame, p.x, p.y)
        result.append(dict(x=p.x, y=p.y, z=p.z, visibility=p.visibility, presence=p.presence,
                           model_m=[q.x, q.y, q.z], camera_m=xyz, depth_quality=quality))
    return result


class Landmarkers(ExitStack):
    def __init__(self, variant, pose_only=False):
        super().__init__()
        self.last_ms = -1
        def options(name):
            return mp.tasks.BaseOptions(model_asset_path=str(MODELS / (name + ".task")))
        with ExitStack() as stack:
            self.pose = stack.enter_context(vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(base_options=options("pose_landmarker_" + variant),
                                             running_mode=vision.RunningMode.VIDEO)))
            if pose_only:
                self.hand = None
                self.enter_context(stack.pop_all())
                return
            self.hand = stack.enter_context(vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(base_options=options("hand_landmarker"),
                                             running_mode=vision.RunningMode.VIDEO, num_hands=2)))
            self.crop = stack.enter_context(vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(base_options=options("hand_landmarker"), num_hands=1)))
            self.retry_ms = 0
            self.worker = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="hand"))
            self.enter_context(stack.pop_all())

    def detect(self, frame):
        rgb = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self.last_ms = max(self.last_ms + 1, frame.sample_mono_us // 1000)
        # Both models read the same immutable RGB image. Complete both before
        # advancing to a new ZED frame, with no queue of old video samples.
        hand_result = (self.worker.submit(self.hand.detect_for_video, image, self.last_ms)
                       if self.hand is not None else None)
        body = self.pose.detect_for_video(image, self.last_ms)
        pose = (points(frame, body.pose_landmarks[0], body.pose_world_landmarks[0])
                if body.pose_landmarks else [])
        if hand_result is None:
            return pose, []
        palms = hand_result.result()
        hands = []
        for norm, world, labels in zip(palms.hand_landmarks, palms.hand_world_landmarks,
                                       palms.handedness, strict=True):
            hands.append(dict(mp_label=labels[0].category_name, score=labels[0].score,
                              landmarks=points(frame, norm, world)))
        if pose and len(hands) == 1 and self.last_ms >= self.retry_ms:
            self.retry_ms = self.last_ms + 120
            self.recover(frame, rgb, pose, hands)
        return pose, hands

    def recover(self, frame, rgb, pose, hands):
        """Try a fresh crop only when a distinct second pose wrist is visible."""
        h, w = rgb.shape[:2]
        def xy(p):
            return np.array([p["x"]*w, p["y"]*h])
        if min(min(p["visibility"], p["presence"]) for p in pose[15:17]) < .65:
            return
        found = xy(hands[0]["landmarks"][0])
        wrists = np.array([xy(p) for p in pose[15:17]])
        distances = np.linalg.norm(wrists-found, axis=1)
        if min(distances) > .12*h or max(distances) < .22*h:
            return
        wrist = wrists[np.argmax(distances)]
        radius = int(np.clip(np.linalg.norm(xy(pose[11])-xy(pose[12]))*.8, .16*h, .32*h))
        x, y = np.maximum(0, np.rint(wrist).astype(int)-radius)
        tile = np.ascontiguousarray(rgb[y:int(wrist[1])+radius, x:int(wrist[0])+radius])
        if min(tile.shape[:2]) < radius:
            return
        result = self.crop.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=tile))
        if not result.hand_landmarks:
            return
        norm = result.hand_landmarks[0]
        for pt in norm:
            pt.x = (x+pt.x*tile.shape[1])/w
            pt.y = (y+pt.y*tile.shape[0])/h
            pt.z *= tile.shape[1]/w
        pts = points(frame, norm, result.hand_world_landmarks[0])
        root = xy(pts[0])
        if np.linalg.norm(root-wrist) < .10*h and np.linalg.norm(root-found) > .14*h:
            label = result.handedness[0][0]
            hands.append(dict(mp_label=label.category_name, score=label.score, landmarks=pts, recovered=True))
            self.retry_ms = self.last_ms  # maintain tracking while the crop succeeds


def overlay(bgr, pose, hands):
    out = bgr.copy()
    h, w = out.shape[:2]
    def draw(landmarks, edges, color):
        coords = [(int(p["x"] * w), int(p["y"] * h)) for p in landmarks]
        for edge in edges:
            cv2.line(out, coords[edge.start], coords[edge.end], color, 2, cv2.LINE_AA)
        for xy in coords:
            cv2.circle(out, xy, 3, (240, 245, 255), -1)
    if pose:
        draw(pose, vision.PoseLandmarksConnections.POSE_LANDMARKS, (40, 205, 255))
    for hand in hands:
        draw(hand["landmarks"], vision.HandLandmarksConnections.HAND_CONNECTIONS, (70, 240, 100))
    return out
