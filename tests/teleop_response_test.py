"""Regression gates on physical elbow feedback, including reversals and loss."""
import json
import subprocess
import sys

import numpy as np

from nodes.retarget.mapper import Mapper
from scripts.teleop_response import simulate


def check(binary):
    mapper = Mapper("config/retarget/aviator.yaml")
    home = {s.prefix+n: q for s in mapper.sides.values() for drive in (s.arm, s.hand)
            for n, q in zip(drive.names, drive.q)}
    joint = mapper.sides["left"].arm.names[3]
    rows = []
    for i in range(130):
        t = i/20
        stamp = 1000000+i*50000
        # First a sub-deadband perturbation, then 2 Hz, then a sudden stop.
        angle = .2*(-1)**i if i < 20 else (3*np.sin(4*np.pi*t) if i < 80 else 0.)
        positions = dict(home)
        positions[joint] += np.radians(angle)
        valid = i < 100 or i >= 106
        tracking = {k: dict(arm=valid, hand=False, arm_sample_us=stamp, fit="RAW",
                            source="DEPTH", directed_motion=True) for k in mapper.sides}
        rows.append((t, dict(positions=positions, sample_mono_us=stamp, tracking=tracking)))

    # A new IK tick can reuse the camera frame, but not its control clock,
    # the original group expiry or an invalidated source.
    first = dict(rows[0][1], valid=True, robot_id=mapper.robot, motion_limits=mapper.limits,
                 control_mono_us=1025000)
    second = dict(first, control_mono_us=1035000)
    for last in [second, dict(second, control_mono_us=1200000)]:
        payload = "".join(json.dumps(c)+"\n" for c in (first, second, last))
        proc = subprocess.run([binary, "models/mjcf/aviator.xml"], input=payload,
                              capture_output=True, text=True)
        assert proc.returncode == 1 and "rejected command 3" in proc.stderr, proc.stderr

    def run(enabled):
        feedback = simulate(binary, mapper, rows, enabled)
        assert all(a["left"]["status"] == "SAFE" for a in feedback[101:106])
        assert feedback[107]["left"]["status"] == "ACTIVE"
        return np.degrees([a["left"]["joint_position"][3]-home[joint] for a in feedback])

    old, new = run(False), run(True)
    np.testing.assert_allclose(new[:20], old[:20], atol=1e-6)
    # Compare steady-state magnitude and phase without a time-shift fit.
    phase = np.arange(40, 80)*np.pi/5
    base, active = [np.mean(x[40:80]*np.exp(-1j*phase))*2j/3 for x in (old, new)]
    print("2 Hz gain dB", 20*np.log10(np.abs([base, active])),
          "delay ms", -np.angle([base, active])*1000/(4*np.pi))
    assert abs(base) < abs(active) < 1.01 and abs(active) > 10**(-3/20)
    assert 0 > np.angle(active) > np.angle(base)
    assert np.max(np.abs(new[80:])) <= 3.01
    assert np.max(np.abs(new[92:])) < .05

    # Monocular fallback without a reliable trend, and predicted poses,
    # should retain exactly the original response.
    for i, (_, cmd) in enumerate(rows):
        for arm in cmd["tracking"].values():
            if i < 40:
                del arm["directed_motion"]  # legacy producer
            elif i < 60:
                arm.update(source="MODEL", directed_motion=False)
            else:
                arm.update(fit="PREDICTED", source="PREDICTED")
                arm["arm_sample_us"] -= 50000
    np.testing.assert_allclose(run(False), run(True), atol=1e-6)


if __name__ == "__main__":
    check(sys.argv[1])
