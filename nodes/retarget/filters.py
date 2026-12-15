"""One Euro smoothing with sampling time in seconds. Speeds use m, rad or ratios."""
from collections import deque

import cv2
import numpy as np


def alpha(dt, cutoff):
    x = 2*np.pi*cutoff*dt
    return x/(1+x)


class MotionTrend:
    """Distinguish small directed movements from oscillation in place."""
    def __init__(self, minimum_speed):
        self.minimum_speed = minimum_speed
        self.samples = deque(maxlen=12)

    def update(self, x, stamp):
        history = self.samples
        while history and stamp-history[0][0] > 150000:
            history.popleft()
        step = np.linalg.norm(x-history[-1][1]) if history else 0.
        history.append((stamp, x, step))
        duration = (stamp-history[0][0])*1e-6
        if len(history) < 4 or duration < .08:
            return False
        distance = np.linalg.norm(x-history[0][1])
        steps = [item[2] for item in history][1:]
        path = sum(steps)
        # A single depth jump followed by still frames also has a straight
        # path. Require the displacement to be spread over several samples.
        return bool(distance > self.minimum_speed*duration and distance > .95*path
                    and max(steps)*len(steps) < 1.8*path)


class OneEuro:
    def __init__(self, settings, angular=False):
        self.minimum, self.beta = map(float, settings)
        if not (0 < self.minimum < 100 and 0 <= self.beta < 1000):
            raise ValueError("Invalid [minimum Hz, speed gain] filter settings")
        self.angular = angular
        self.reset()

    def reset(self):
        self.previous = self.value = self.time = None
        self.rate = 0.

    def update(self, x, stamp, response=1.):
        dt = (stamp-self.time)*1e-6 if self.time is not None else 0.
        if 0 < dt < .2:
            delta = cv2.Rodrigues(x @ self.previous.T)[0] if self.angular else x-self.previous
            self.rate += alpha(dt, 1.)*(delta/dt - self.rate)
            speed = np.linalg.norm(self.rate) if np.ndim(self.rate) else abs(self.rate)
            gain = alpha(dt, response*(self.minimum + self.beta*speed))
            if self.angular:
                shift = cv2.Rodrigues(x @ self.value.T)[0]
                gain = min(gain, 5*dt/max(1e-8, np.linalg.norm(shift)))
                self.value = cv2.Rodrigues(gain*shift)[0] @ self.value
            else:
                self.value = self.value + gain*(x-self.value)
        else:
            self.value, self.rate = x, 0.
        self.previous, self.time = x, stamp
        return self.value


class BodyFilter:
    def __init__(self, cfg):
        self.response = tuple(map(float, cfg.get("body_response", (1., 1.))))
        if len(self.response) != 2 or not 0 < self.response[0] <= 1 <= self.response[1] <= 2:
            raise ValueError("Expected body_response [rest, motion] bracketing 1")
        self.joints = [OneEuro(cfg.get(k, default)) for k, default in (
            ("shoulder", (1., 3.)), ("elbow", (1.3, 4.)), ("wrist", (1.5, 5.)))]
        self.extension = OneEuro((1.8, .3))
        self.trend = MotionTrend(.015)

    def reset(self):
        self.trend.samples.clear()
        for f in [*self.joints, self.extension]:
            f.reset()

    def update(self, body, evidence, stamp):
        # Use a common translation-free origin so changing from model to
        # optical coordinates cannot inject an origin jump into the filters.
        points = np.stack((np.zeros(3), body[1], body[0]))
        points -= points.mean(axis=0)
        # Use a common gain schedule for all three points. Dampen sensor
        # noise at rest and catch up as the unfiltered pose moves away.
        response = 1.
        self.moving = self.trend.update(body, stamp)
        if self.joints[0].value is not None and self.response != (1., 1.):
            residual = points - np.array([f.value for f in self.joints])
            distance = np.max(np.linalg.norm(residual, axis=1))
            t = np.clip((distance-.008)/.025, 0., 1.)
            rest, moving = self.response
            response = rest + (moving-rest)*t*t*(3-2*t)
            if self.moving:
                response = max(response, 1.6)
        s, e, w = (f.update(x, stamp, response) for f, x in zip(self.joints, points))
        return np.stack((w-s, e-s)), self.extension.update(evidence, stamp)
