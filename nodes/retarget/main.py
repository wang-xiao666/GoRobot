"""ZMQ camera.skeleton to named simulation targets."""
import argparse
import json
from pathlib import Path
import socket
import sys
import time
import uuid
from xml.etree.ElementTree import ParseError

import yaml
import zmq

from .demo import skeleton
from .kinematics import Tree
from .mapper import ALGORITHMS, Mapper

ROOT = Path(__file__).resolve().parents[2]
CLOCK = socket.gethostname()[:80] + "-" + Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def mono():
    return time.monotonic_ns() // 1000


def inputs(sub, demo, camera):
    if demo:
        start = time.monotonic()
        seq = 0
        while True:
            time.sleep(max(0, start + seq / 30 - time.monotonic()))
            seq += 1
            yield skeleton(seq, mono(), CLOCK, camera)
    while True:
        parts = sub.recv_multipart()
        for _ in range(4):
            if not sub.poll(0):
                break
            parts = sub.recv_multipart()
        if len(parts) == 2 and parts[0] == b"camera.skeleton" and len(parts[1]) <= 131072:
            try:
                yield json.loads(parts[1])
            except (ValueError, RecursionError):
                continue


def commands(mapper, sub, demo, endpoint):
    if mapper.controller is None:
        for msg in inputs(sub, demo, mapper.camera):
            try:
                received = mono()
                result = mapper.process(msg, received, CLOCK)
            except (KeyError, IndexError, ValueError, TypeError, ArithmeticError) as exc:
                print(f"Rejected skeleton {exc}", file=sys.stderr)
                continue
            if result is not None:
                yield msg, received, result
        return

    # Only one frame is ever being estimated. New arrivals replace the waiting
    # frame; the control clock never waits for skeleton inference to finish.
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = queued = current = None
        seq = 0
        deadline = camera_due = mono()
        for topic in (b"arm.state", b"hand.state"):
            sub.setsockopt(zmq.SUBSCRIBE, topic)
        if demo:
            sub.connect(endpoint)
        while True:
            now = mono()
            if demo and now >= camera_due:
                seq += 1
                queued = skeleton(seq, now, CLOCK, mapper.camera)
                camera_due = now+33333
            for _ in range(12):
                if not sub.poll(0):
                    break
                parts = sub.recv_multipart()
                if len(parts) != 2 or len(parts[1]) > 131072:
                    continue
                try:
                    value = json.loads(parts[1])
                    if not isinstance(value, dict):
                        continue
                    if parts[0] == b"camera.skeleton" and not demo:
                        queued = value
                    elif (parts[0] in (b"arm.state", b"hand.state") and
                          value.get("clock_id") == CLOCK and value.get("publisher_id") == "simulation"):
                        mapper.controller.feedback[parts[0].split(b".")[0].decode()] = value
                except (ValueError, RecursionError):
                    continue
            if pending is None and queued is not None:
                incoming, received = queued, mono()
                queued = None
                pending = pool.submit(mapper.skeleton.process, incoming, received, CLOCK)
            now = mono()
            if now < deadline:
                if deadline-now >= 1000:
                    sub.poll(min(2, (deadline-now)//1000))
                else:
                    time.sleep((deadline-now)/1e6)
                continue
            deadline += (1+(now-deadline)//10000)*10000
            frame = None
            if pending is not None and pending.done():
                try:
                    frame = pending.result()
                except (KeyError, IndexError, ValueError, TypeError, ArithmeticError) as exc:
                    print(f"Rejected skeleton {exc}", file=sys.stderr)
                pending = None
                if frame is not None:
                    current = incoming, received
            if current is None:
                continue
            msg, when = current
            if now-msg["sample_mono_us"] >= 120000:
                current = None
                continue
            result = mapper.control(msg, frame, now)
            if result is not None:
                yield msg, when, result
                if not result["valid"]:
                    current = None


def run(args):
    if args.inspect_urdf:
        tree = Tree(args.inspect_urdf)
        print("Roots", sorted(tree.links - tree.parents.keys()))
        for child, (parent, joint) in tree.parents.items():
            source = joint.find("mimic")
            role = f"mimic {source.get('joint')}" if source is not None else joint.get("type")
            print(f"{parent} -> {child}  {joint.get('name')}  ({role})")
        return
    mapper = Mapper(args.profile, args.algorithm)
    if args.check:
        print(mapper.robot)
        for name, s in mapper.sides.items():
            print(name, "arm", [s.prefix+n for n in s.arm.names])
            if s.hand:
                print(name, "hand", dict(zip([s.prefix+n for n in s.hand.names], s.hand.features)))
                print(name, "mimic", [s.prefix+n for n in s.hand.relations if n not in s.hand.names])
        return
    endpoints = yaml.safe_load(args.system.read_text())["bus"]
    if not all(endpoints[k].startswith("tcp://127.0.0.1:") for k in ("publish", "subscribe")):
        raise ValueError("Simulation requires local bus endpoints")
    session, seq, last = uuid.uuid4().hex, 0, None
    with zmq.Context() as ctx, ctx.socket(zmq.SUB) as sub, ctx.socket(zmq.PUB) as pub:
        sub.linger = pub.linger = 0
        pub.sndhwm = 2
        if not args.demo:
            sub.rcvhwm = 4
            sub.setsockopt(zmq.SUBSCRIBE, b"camera.skeleton")
            sub.connect(endpoints["subscribe"])
        if not args.no_publish:
            pub.connect(endpoints["publish"])
        if args.ready_file:
            args.ready_file.touch()
        print(f"READY retarget {mapper.robot} algorithm={mapper.algorithm} input={'demo' if args.demo else 'camera.skeleton'} "
              f"output={'off' if args.no_publish else 'retarget.joints'}", file=sys.stderr)
        for msg, received, result in commands(mapper, sub, args.demo, endpoints["subscribe"]):
            seq += 1
            result.update(algorithm=mapper.algorithm, map_received_us=received, map_ready_us=mono(),
                          msg_type="RetargetJoints", version="1.0", sequence=seq, timestamp=time.time_ns()//1000,
                          sample_mono_us=msg["sample_mono_us"], clock_id=CLOCK, session_id=session,
                          publisher_id="retarget", source_sequence=msg["sequence"], demo=args.demo)
            data = json.dumps(result, allow_nan=False, separators=(",", ":"))
            if not args.no_publish:
                pub.send_multipart([b"retarget.joints", data.encode()])
            if args.json:
                print(data, flush=True)
            status = [(k, v.get("reason", v["status"]), v["hand_status"], v["arm"], v["hand"])
                      for k, v in result["tracking"].items()]
            if status != last:
                details = []
                for k, arm, hand, _, active in status:
                    t = result["tracking"][k]
                    details.append(f"{k}={arm}/{t['source']} hand={hand} update={int(active)} "
                                   f"lost_ms={t.get('arm_lost_ms', 0)}/{t.get('hand_lost_ms', 0)} "
                                   f"recovered_ms={t.get('arm_recovered_ms', 0)}/{t.get('hand_recovered_ms', 0)}")
                print(" ".join(details), file=sys.stderr)
                last = status
            if args.frames and seq >= args.frames:
                break


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--algorithm", choices=ALGORITHMS, default="classic")
    cli.add_argument("--profile", type=Path, default=ROOT / "config/retarget/aviator.yaml")
    cli.add_argument("--system", type=Path, default=ROOT / "config/system.yaml")
    cli.add_argument("--inspect-urdf", type=Path, help="List links, joints and mimic parents")
    cli.add_argument("--check", action="store_true", help="Validate URDF and list independent joints")
    cli.add_argument("--demo", action="store_true", help="Generate test skeletons at 30 Hz")
    cli.add_argument("--frames", type=int)
    cli.add_argument("--ready-file", type=Path, help="Touch after loading model and connecting to bus")
    cli.add_argument("--json", action="store_true")
    cli.add_argument("--no-publish", action="store_true")
    try:
        run(cli.parse_args())
    except KeyboardInterrupt:
        pass
    except (ValueError, KeyError, TypeError, OSError, ParseError, yaml.YAMLError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
