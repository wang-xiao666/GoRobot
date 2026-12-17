"""Local operator preview with optional paired simulation monitoring."""
import json
import os
import time

import cv2
import zmq

from .landmarks import overlay
from .calibration import guide

JOINT_COLORS = {"OBSERVED": (80, 218, 64), "FUSED": (0, 222, 255),
                "REBUILT": (255, 160, 50), "PREDICTED": (0, 130, 255),
                "HOLD": (50, 50, 235)}


class LiveView:
    title = "GoRobot | Operator"

    def __init__(self, source, context=None, endpoint=None):
        self.start = time.monotonic()
        self.count = 0
        self.fps = 0.
        self.source = {"uvc": "ZED 2i   /   UVC   /   No depth",
                       "zed2i": "ZED 2i   /   SDK   /   Depth"}.get(source, source.upper())
        self.sub = None
        self.state = {}
        self.key = -1
        self.tracks = {}
        self.reference = {}
        self.width = None
        self.recording = None
        if endpoint_out := os.getenv("GOROBOT_RECORDER"):
            self.recording = (context or zmq.Context.instance()).socket(zmq.PUSH)
            self.recording.linger = 0
            self.recording.sndhwm = 2
            self.recording.immediate = 1
            self.recording.connect(endpoint_out)
        if os.getenv("GOROBOT_PAIRED_VIEW"):
            import glfw
            if glfw.init():
                try:
                    x, y, w, h = glfw.get_monitor_workarea(glfw.get_primary_monitor())
                    self.width = min(w//2 - 20, int((h-160)*16/9))
                    cv2.namedWindow(self.title, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
                    cv2.moveWindow(self.title, x+10, y+(h-self.width*9//16-120)//2)
                finally:
                    glfw.terminate()
            if context is not None:
                self.sub = context.socket(zmq.SUB)
                self.sub.linger = 0
                self.sub.rcvhwm = 64
                for topic in (b"arm.state", b"hand.state", b"retarget.joints"):
                    self.sub.subscribe(topic)
                self.sub.connect(endpoint)

    def close(self):
        if self.recording is not None:
            try:
                self.recording.send_json(dict(view="end", us=time.monotonic_ns()//1000), zmq.DONTWAIT)
            except zmq.Again:
                pass
            self.recording.close(linger=100)
        if self.sub is not None:
            self.sub.close()
        cv2.destroyAllWindows()

    def feedback(self):
        for _ in range(64):
            if not self.sub.poll(0):
                break
            parts = self.sub.recv_multipart()
            if len(parts) != 2:
                continue
            try:
                msg = json.loads(parts[1])
                if msg["publisher_id"] in ("simulation", "retarget"):
                    self.state[parts[0]] = msg
            except (TypeError, ValueError, KeyError):
                continue
        now = time.monotonic_ns() // 1000
        result = []
        for side in ("left", "right"):
            labels = []
            for topic, key in ((b"arm.state", "arms"), (b"hand.state", "hands")):
                msg = self.state.get(topic, {})
                if now - msg.get("sample_mono_us", 0) > 300000:
                    labels.append("offline")
                else:
                    status = msg[key][side]["status"]
                    labels.append("active" if status == "ACTIVE" else "hold")
            target = self.state.get(b"retarget.joints", {})
            if now - target.get("sample_mono_us", 0) > 300000:
                target = {}
            self.reference = target.get("reference_frame", {})
            track = target.get("tracking", {}).get(side, {})
            self.tracks[side] = track
            actual = self.state.get(b"arm.state", {}).get("arms", {}).get(side, {})
            bend = ""
            if (labels[0] == "active" and "human_flex_deg" in track and "target_flex_deg" in track
                    and "elbow_flex_deg" in actual
                    and now - target.get("sample_mono_us", 0) < 200000):
                bend = (f"   Bend {track['human_flex_deg']:.0f}/"
                        f"{track['target_flex_deg']:.0f}/{actual['elbow_flex_deg']:.0f}")
            summary = f"{side[0].upper()}   Arm {labels[0]}   Hand {labels[1]}{bend}"
            if track:
                arm = track.get("reason", track["status"]) if not track["arm"] else track["source"]
                if track.get("arm") and track.get("fit") == "REBUILT":
                    arm = "REBUILT"
                elif track.get("arm") and track.get("fit") == "PREDICTED":
                    arm = f"PRED {track['prediction_ms']}ms"
                hand = track["hand_status"]
                if not track["hand"]:
                    hand += f" {min(track.get('hand_lost_ms', 0), 9999)}ms"
                detail = f"{arm}  |  {hand}  |  cmd {'ON' if track['hand'] else 'OFF'}"
            else:
                detail = "Waiting for retarget.joints"
            result.append((summary, detail))
        return result

    def record(self, out, message):
        # Use the same feedback snapshot as the labels. The command can refer
        # to an earlier source frame, so preserve both sequence numbers.
        header = dict(view="operator", us=time.monotonic_ns()//1000,
                      w=out.shape[1], h=out.shape[0],
                      camera={k: message.get(k) for k in ("sequence", "sample_mono_us", "source",
                              "status", "pose_model", "session_id", "arm_lengths_m", "sensor_us",
                              "multiview", "vision_ready_us")})
        target = self.state.get(b"retarget.joints", {})
        header["camera"].update(arm_points=message.get("pose", [])[11:17],
                                hip_points=message.get("pose", [])[23:25],
                                hands=message.get("hands", []), intrinsics=message.get("intrinsics"),
                                image_width=message.get("image_width"), image_height=message.get("image_height"))
        header["command"] = {k: target.get(k) for k in ("source_sequence", "sample_mono_us",
                                                        "tracking", "positions", "reference_frame",
                                                        "map_received_us", "map_ready_us", "algorithm",
                                                        "control_mono_us", "collision_hold", "feedback_used") if k in target}
        for topic, group, fields in (
                (b"arm.state", "arms", ("status", "elbow_flex_deg", "joint_position", "wrist_center_m")),
                (b"hand.state", "hands", ("status", "drive_position_normalized"))):
            state = self.state.get(topic, {})
            header[group] = {"sample_mono_us": state.get("sample_mono_us")}
            for side, values in state.get(group, {}).items():
                header[group][side] = {k: values.get(k) for k in fields}
        try:
            self.recording.send_multipart([json.dumps(header, separators=(",", ":")).encode(), out],
                                          flags=zmq.DONTWAIT, copy=False)
        except zmq.Again:
            pass  # A busy encoder must not delay the next camera sample.

    def show(self, bgr, pose, hands, calibration=None, message=None):
        self.count += 1
        elapsed = time.monotonic() - self.start
        if elapsed >= .7:
            self.fps, self.start, self.count = self.count / elapsed, time.monotonic(), 0
        image = overlay(bgr, pose, hands)
        rows = self.feedback() if self.sub is not None else []
        if calibration is not None:
            image = guide(image, calibration)
            rows = []
        elif rows and pose:
            h, w = image.shape[:2]
            for i, side in enumerate(("left", "right")):
                t = self.tracks.get(side, {})
                if not t:
                    continue
                for idx, name in ((11, "shoulder"), (13, "elbow"), (15, "wrist")):
                    joint = t.get("joints", {}).get(name, {})
                    status = joint.get("status", "HOLD")
                    pt = pose[idx+i]
                    uv = joint.get("uv", [pt.get("x"), pt.get("y")])
                    if None in uv:
                        continue
                    xy = round(uv[0]*w), round(uv[1]*h)
                    color = JOINT_COLORS.get(status, JOINT_COLORS["HOLD"])
                    cv2.circle(image, xy, 10, color, 3, cv2.LINE_AA)
                    if status == "PREDICTED":
                        cv2.putText(image, f"{joint['confidence']:.0%}", (xy[0]+12, xy[1]-8),
                                    cv2.FONT_HERSHEY_SIMPLEX, .5, color, 2, cv2.LINE_AA)
        if self.width:
            image = cv2.resize(image, (self.width, round(self.width*image.shape[0]/image.shape[1])))
        w = image.shape[1]
        scale = w / 900
        bar = round(40 * scale)
        out = cv2.copyMakeBorder(image, bar, 2*bar if self.sub is not None else 0, 0, 0,
                                 cv2.BORDER_CONSTANT, value=(33, 27, 22))

        def label(text, x, y, color=(242, 235, 227)):
            cv2.putText(out, text, (round(x * w), y), cv2.FONT_HERSHEY_SIMPLEX,
                        .56 * scale, color, 1, cv2.LINE_AA)

        row = round(bar*.67)
        multi = (message or {}).get("multiview")
        if multi:
            skew = f"{multi['skew_ms']:+.1f}ms" if "skew_ms" in multi else "no B"
            palms = len(multi.get("fused_palms", []))
            points = len(multi["sources"])
            detail = f"{points} pts + {palms} palms" if palms else f"{points} pts"
            label(f"Dual {multi['status']}  {detail}  {skew}", .018, row,
                  (90, 230, 170) if points or palms else (40, 170, 255))
        else:
            label(self.source, .018, row)
        label(f"{self.fps:.1f} fps", .42, row)
        if calibration is None:
            label(f"Body {len(pose)}", .56, row, (40, 205, 255))
            label(f"Hands {len(hands)}", .69, row, (70, 240, 100))
            label("C  Calibrate", .83, row)
            if self.reference.get("status", "CAMERA") != "CAMERA":
                status = self.reference["status"]
                text = f"Torso {status}   yaw {self.reference['yaw_deg']:+.0f} deg"
                color = (95, 235, 160) if status in ("YAW", "FULL") else (50, 170, 255)
                cv2.rectangle(out, (0, bar), (round(w*.33), bar+row+5), (33, 27, 22), -1)
                label(text, .018, bar+row, color)
        else:
            label("CALIBRATION   /   PAUSED", .59, row, (40, 205, 255))
        if self.sub is not None:
            for i, (summary, detail) in enumerate(rows):
                label(summary, .018 + .5*i, out.shape[0] - 2*bar + row)
                label(detail, .018 + .5*i, out.shape[0] - bar + row - 3, (199, 191, 177))
            if calibration is not None:
                label("C   Restart       S   Skip       SPACE   Start when ready", .08, out.shape[0]-bar)
        if self.recording is not None:
            self.record(out, message or {})
        cv2.imshow(self.title, out)
        self.key = cv2.waitKey(1) & 0xff
        return (self.key not in (27, ord("q")) and
                cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) >= 1)
