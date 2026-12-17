"""GoRobot operator camera. Publishes perception only, never actuator commands."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import signal
import socket
import sys
import time
import uuid

import yaml
import zmq

from .capture import image_frames, open_zed, open_uvc, zed_devices
from .calibration import Calibration
from .landmarks import Landmarkers
from .live_view import LiveView
from .preview_client import PreviewClient

ROOT = Path(__file__).resolve().parents[2]
TOPIC = b"camera.skeleton"


def run(args):
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    variant = args.pose or cfg["pose_model"]
    if variant not in ("lite", "full", "heavy"):
        raise ValueError("Invalid pose_model")
    camera_id = cfg["camera_id"]
    session = uuid.uuid4().hex
    clock = socket.gethostname()[:80] + "-" + Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
    source = "image" if args.image else "svo" if args.svo else "zed2i"
    with ExitStack() as stack:
        dual = getattr(args, "dual", False) is True
        if dual:
            from nodes.multiview.fusion import dual_frames
            models = stack.enter_context(Landmarkers(variant))
            samples = stack.enter_context(dual_frames(args.dual_config, models, variant, args.side_palms))
        elif args.image:
            frames = image_frames(args.image, cfg["camera"]["fps"])
        elif args.svo:
            frames = stack.enter_context(open_zed(cfg["camera"], args.svo))
        else:
            devices = list(zed_devices())
            auto_uvc = (args.backend == "auto" and len(devices) == 1 and devices[0][1] < 5000
                        and not cfg["camera"].get("serial"))
            if args.backend == "uvc" or auto_uvc:
                if len(devices) != 1 or cfg["camera"].get("serial"):
                    raise RuntimeError("UVC requires a single ZED 2i and no serial override")
                source = "uvc"
                print(f"ZED {devices[0][1]} Mbps, UVC 左目兼容模式，无深度。", file=sys.stderr)
                frames = stack.enter_context(open_uvc(devices[0], cfg["camera"]["fps"]))
            else:
                frames = stack.enter_context(open_zed(cfg["camera"]))
        if not dual:
            models = stack.enter_context(Landmarkers(variant))
            samples = ((f, *models.detect(f), None) for f in frames)
        publisher = None
        if not args.no_publish:
            system = yaml.safe_load((args.config.parent / cfg["system"]).read_text(encoding="utf-8"))
            endpoint = args.pub_endpoint or system["bus"]["publish"]
            ctx = stack.enter_context(zmq.Context())
            publisher = stack.enter_context(ctx.socket(zmq.PUB))
            publisher.sndhwm = 2
            publisher.linger = 0
            publisher.connect(endpoint)
        preview = PreviewClient({} if args.no_publish or args.no_preview else cfg["preview"],
                                camera_id, publisher_id="zed2i")
        stack.callback(preview.close)
        if args.show:
            view = LiveView(source, ctx, system["bus"]["subscribe"]) if publisher is not None else LiveView(source)
            stack.callback(view.close)
        depth = source in ("zed2i", "svo")
        calibration = Calibration(depth) if args.calibrate else None
        lengths = None
        print(f"READY zed2i source={source} pose={variant} "
              f"camera.skeleton={endpoint if publisher is not None else 'off'}", file=sys.stderr)
        for seq, (frame, pose, hands, dual_info) in enumerate(samples, start=1):
            height, width = frame.bgr.shape[:2]
            if calibration is not None:
                calibration.update(pose, width/height, frame.sample_mono_us)
            valid = bool(pose or hands)
            message = dict(msg_type="CameraSkeleton", version="1.0", sequence=seq,
                           timestamp=time.time_ns() // 1000, clock_id=clock, session_id=session,
                           publisher_id="zed2i", camera_id=camera_id, frame_id=seq, source=source,
                           sample_mono_us=frame.sample_mono_us, sensor_us=frame.sensor_ns // 1000 if frame.sensor_ns is not None else None,
                           image_width=width, image_height=height, intrinsics=frame.intrinsics,
                           status="TRACKING" if valid else "SEARCHING", valid=valid,
                           pose_model=variant, pose=pose, hands=hands)
            if dual_info is not None:
                message["multiview"] = dual_info
            if calibration is not None:
                message.update(valid=False, status="CALIBRATING", pose=[], hands=[])
            elif lengths:
                message["arm_lengths_m"] = lengths
            message["vision_ready_us"] = time.monotonic_ns() // 1000
            payload = json.dumps(message, allow_nan=False, separators=(",", ":"))
            if publisher is not None:
                publisher.send_multipart([TOPIC, payload.encode()])
            if args.json:
                print(payload, flush=True)
            preview.submit(frame.bgr, session_id=session, clock_id=clock, frame_id=seq,
                           sample_mono_us=frame.sample_mono_us)
            if args.show:
                if not view.show(frame.bgr, pose, hands, calibration, message):
                    break
                if view.key == ord("c"):
                    calibration = Calibration(depth)
                    session = uuid.uuid4().hex
                elif calibration is not None and (view.key == ord("s") or
                        (view.key == 32 and calibration.lengths is not None)):
                    if view.key == 32:
                        lengths = calibration.lengths
                    calibration = None
                    session = uuid.uuid4().hex
            if args.frames and seq >= args.frames:
                break


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=ROOT / "config/zed2i.yaml")
    src = cli.add_mutually_exclusive_group()
    src.add_argument("--dual", action="store_true", help="Fuse calibrated front and side ZED 2i")
    cli.add_argument("--side-palms", action="store_true", help="Use timely side-view palm observations with --dual")
    cli.add_argument("--dual-config", type=Path, default=ROOT / "config/dual_zed.yaml")
    src.add_argument("--image", type=Path, help="Repeat a still image without SDK or depth")
    src.add_argument("--svo", type=Path, help="Read a ZED SVO/SVO2 with depth through the SDK")
    src.add_argument("--backend", choices=["auto", "sdk", "uvc"], default="auto",
                     help="auto uses SDK except on a USB 2 link, uvc reads raw left RGB only")
    cli.add_argument("--pose", choices=["lite", "full", "heavy"])
    cli.add_argument("--frames", type=int, default=0, help="Stop after N frames (0 = unlimited)")
    cli.add_argument("--pub-endpoint", help="Override ZMQ bus input")
    cli.add_argument("--json", action="store_true", help="Print JSON lines to stdout")
    cli.add_argument("--show", action="store_true", help="Show local skeleton overlay")
    cli.add_argument("--calibrate", action="store_true", help="Start the two-pose guide before tracking")
    cli.add_argument("--no-preview", action="store_true", help="Disable JPEG preview socket")
    cli.add_argument("--no-publish", action="store_true", help="Disable both ZMQ outputs")
    args = cli.parse_args()
    if args.side_palms and not args.dual:
        cli.error("--side-palms requires --dual")
    if args.calibrate:
        args.show = True
    if args.frames < 0:
        cli.error("--frames must be nonnegative")

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        run(args)
    except KeyboardInterrupt:
        pass
    except (ValueError, OSError, RuntimeError, KeyError, AttributeError, zmq.ZMQError) as error:
        cli.exit(1, f"zed2i: {error}\n")


if __name__ == "__main__":
    main()
