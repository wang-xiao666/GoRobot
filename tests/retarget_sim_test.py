"""Exercise skeleton -> mapper -> bus -> MuJoCo -> measured feedback on private ports."""
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np
import yaml
import zmq

from nodes.retarget.demo import skeleton
from nodes.retarget.main import CLOCK, mono


@contextmanager
def simulation(bus_path, sim_path, duration=25, algorithm="classic"):
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        with ExitStack() as ports:
            socks = [ports.enter_context(socket.socket()) for _ in range(3)]
            for sock in socks:
                sock.bind(("127.0.0.1", 0))
            pub, sub, rpc = [f"tcp://127.0.0.1:{sock.getsockname()[1]}" for sock in socks]
        system = tmp / "system.yaml"
        system.write_text(yaml.safe_dump(dict(robot=str(Path("config/robot.yaml").resolve()),
                                              config_id="aviator-control-v1", manipulator_service=rpc,
                                              command_timeout_ms=50, origin_timeout_ms=100,
                                              bus=dict(publish=pub, subscribe=sub))))

        def launch(*cmd):
            proc = stack.enter_context(subprocess.Popen(cmd))
            stack.callback(proc.terminate)
            return proc

        bus = launch(bus_path, "--config", system, "--lock-file", tmp / "bus.lock")
        sim = launch(sim_path, "--config", system, "--retarget", "--headless", "--duration", str(duration))
        node = launch(sys.executable, "-m", "nodes.retarget.main", "--system", system, "--algorithm", algorithm,
                      "--ready-file", tmp / "ready")
        ctx = stack.enter_context(zmq.Context())
        src = stack.enter_context(ctx.socket(zmq.PUB))
        sink = stack.enter_context(ctx.socket(zmq.SUB))
        src.linger = sink.linger = 0
        src.connect(pub)
        for topic in (b"arm.state", b"hand.state", b"retarget.joints"):
            sink.setsockopt(zmq.SUBSCRIBE, topic)
        sink.connect(sub)
        states = {}
        start = time.monotonic()

        def read(ms):
            assert all(p.poll() is None for p in (bus, node, sim))
            assert time.monotonic() < start+duration-2, list(states)
            if sink.poll(ms):
                topic, body = sink.recv_multipart()
                states[topic] = json.loads(body)

        while not (tmp / "ready").exists() or not {b"arm.state", b"hand.state"} <= states.keys():
            read(100)
        yield src, states, read


def check():
    with simulation(sys.argv[1], sys.argv[2], algorithm=sys.argv[3] if len(sys.argv) > 3 else "classic") as (src, states, read):
        sides = ("left", "right")
        home = {s: np.array(states[b"arm.state"]["arms"][s]["joint_position"]) for s in sides}
        motion, closure = dict.fromkeys(sides, 0.), dict.fromkeys(sides, 0.)
        begin = time.monotonic()
        for seq in range(1, 85):
            src.send_multipart([b"camera.skeleton", json.dumps(skeleton(seq, mono(), CLOCK)).encode()])
            while time.monotonic() < begin + seq/30:
                read(5)
            for s in sides:
                arm = states[b"arm.state"]["arms"][s]
                hand = states[b"hand.state"]["hands"][s]
                if arm["status"] == "ACTIVE":
                    motion[s] = max(motion[s], float(np.linalg.norm(arm["joint_position"]-home[s])))
                if hand["status"] == "ACTIVE":
                    closure[s] = max(closure[s], 1-min(hand["drive_position_normalized"][2:]))
        print("Measured joint displacement norm (rad)", motion, "finger closure", closure)
        assert min(motion.values()) > .1 and min(closure.values()) > .4
        # Restart with both arms extended, then bend 90 degrees. Check actual
        # MuJoCo anchors, not commanded joint values or the mapper's own FK.
        for bend in (0, 90):
            for seq in range(1, 51):
                msg = skeleton(seq, mono(), CLOCK)
                msg.update(session_id=f"absolute-{bend}", hands=[])
                for i, x in enumerate((.2, -.2)):
                    y, z = (.3, 1.4) if bend else (0, 1.1)
                    for k, p in zip((11, 13, 15), ([x, 0, 1.4], [x, y, z], [x, y, z-.25])):
                        msg["pose"][k+i]["camera_m"] = p
                src.send_multipart([b"camera.skeleton", json.dumps(msg).encode()])
                until = time.monotonic()+1/30
                while time.monotonic() < until:
                    read(4)
            for side in sides:
                feedback = states[b"arm.state"]["arms"][side]
                target = states[b"retarget.joints"]["tracking"][side]
                error = np.linalg.norm(np.subtract(feedback["wrist_center_m"], target["wrist_goal_m"]))
                print(side, bend, "measured bend", feedback["elbow_flex_deg"], "wrist error (m)", error)
                assert feedback["status"] == "ACTIVE"
                assert abs(feedback["elbow_flex_deg"] - bend) < 2 and error < .01
        # From elbows down and forearms forward, sweep through the two
        # shoulder singularities and back. Check measured joint excursions.
        joints = {s: [] for s in sides}
        for seq in range(1, 166):
            msg = skeleton(seq, mono(), CLOCK)
            msg.update(session_id="shoulder-sweep", hands=[])
            theta = np.radians(120)*np.sin(np.pi*min(150, seq-1)/150)
            for i, x in enumerate((.2, -.2)):
                shoulder = np.array([x, 0, 1.4])
                elbow = shoulder + .30*np.array([(-1)**i*np.sin(theta), np.cos(theta), 0])
                for k, p in zip((11, 13, 15), (shoulder, elbow, elbow-[0, 0, .25])):
                    msg["pose"][k+i]["camera_m"] = p.tolist()
            src.send_multipart([b"camera.skeleton", json.dumps(msg).encode()])
            until = time.monotonic()+1/30
            while time.monotonic() < until:
                read(4)
            for side in sides:
                joints[side].append(states[b"arm.state"]["arms"][side]["joint_position"])
        for side in sides:
            ranges = np.degrees(np.ptp(joints[side], axis=0))
            print(side, "measured shoulder ranges (deg)", ranges[:3])
            assert ranges[1] > 105 and max(ranges[0], ranges[2]) < 40
        # Lose both elbows, then the whole pose. Fresh hands must continue
        # independently for longer than the arm watchdog, even at low label confidence.
        for seq in range(1, 56):
            msg = skeleton(1, mono(), CLOCK)
            msg.update(sequence=seq, session_id="fingers-only")
            for h in msg["hands"]:
                h["score"] = .51
            for i in (13, 14):
                msg["pose"][i]["visibility"] = .05
            if seq > 5:
                msg["pose"] = []
            src.send_multipart([b"camera.skeleton", json.dumps(msg).encode()])
            until = time.monotonic()+1/30
            while time.monotonic() < until:
                read(4)
        for side in sides:
            arm = states[b"arm.state"]["arms"][side]
            hand = states[b"hand.state"]["hands"][side]
            assert arm["status"] == "SAFE" and hand["status"] == "ACTIVE"
            assert min(hand["drive_position_normalized"][2:]) > .79
        print("PASS independent fingers with occluded elbows and body")
        until = time.monotonic()+.45
        while time.monotonic() < until:
            read(10)
        for topic, field in ((b"arm.state", "arms"), (b"hand.state", "hands")):
            assert all(states[topic][field][s]["status"] == "SAFE" for s in sides)
        print("PASS feedback and watchdog")


if __name__ == "__main__":
    check()
