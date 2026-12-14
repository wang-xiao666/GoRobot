"""Deterministic skeletal input for exercising the full mapper without a camera."""
import math

import numpy as np


def skeleton(seq, stamp, clock, camera="zed2i"):
    phase = max(0, seq - 15) * math.pi / 60
    pose, hands = [{} for _ in range(33)], []
    for i, sign in enumerate((1, -1)):
        curl = (1 - math.cos(phase * (1 + .3*i))) / 2
        shoulder = [.2 * sign, -.12, 1.4]
        elbow = [.27 * sign, .13 - .04*curl, 1.28]
        wrist = [(.3 + .05*curl)*sign, .04 - .13*curl, 1.05 - .05*curl]
        for k, xyz in zip((11, 13, 15), (shoulder, elbow, wrist)):
            pose[k+i] = dict(x=.5+xyz[0]*.6, y=.5+xyz[1], visibility=1., presence=1.,
                             camera_m=xyz, model_m=xyz)
        points = [[0, 0, 0]]
        for j in range(5):
            x = (j-2.5)*.023*sign
            v = np.array([x, -.035 if not j else -.08, 0.])
            points.append(v.tolist())
            for k in range(3):
                theta = (k+1)*1.25*curl
                v += np.array([0., -.026*math.cos(theta), .026*math.sin(theta)])
                points.append(v.tolist())
        hands.append(dict(score=1., landmarks=[dict(x=pose[15+i]["x"], y=pose[15+i]["y"],
                                                    model_m=p) for p in points]))
    return dict(msg_type="CameraSkeleton", version="1.0", publisher_id="zed2i", camera_id=camera,
                source="zed2i", session_id="demo", sequence=seq, sample_mono_us=stamp,
                clock_id=clock, image_width=1280, image_height=720, valid=True, pose=pose, hands=hands)
