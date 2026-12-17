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


class StillnessGate:
    """Keep a fixed task reference through small, directionless fluctuations.

    The measurement history remains live. In particular, compare slow motion
    against the stationary reference, never against the last emitted step.
    """
    def __init__(self, radius, angular=False):
        self.angular = angular
        self.radius = float(radius)
        if not np.isfinite(self.radius) or self.radius < 0:
            raise ValueError("Invalid stillness radius")
        self.history = deque(maxlen=32)
        self.reset()

    def reset(self):
        self.history.clear()
        self.anchor = None
        self.raw_center = None
        self.outside = False

    def update(self, raw, filtered, stamp, scale=1.):
        if not self.radius:
            return filtered
        radius = self.radius*scale
        h = self.history
        if h and not 0 < stamp-h[-1][0] < 150000:
            self.reset()
        while h and stamp-h[0][0] > 320000:
            h.popleft()
        step = np.linalg.norm(raw-h[-1][1]) if h else 0.
        h.append((stamp, raw, filtered, step))
        # A coherent small displacement is meaningful even inside the radius.
        # Use measurements, not the low-pass filter's own settling motion.
        moving = False
        if len(h) >= 5:
            net = np.linalg.norm(raw-h[-5][1])
            steps = [h[-j][3] for j in (1, 2, 3, 4)]
            path = sum(steps)
            moving = net > .02*self.radius and net > .965*path and max(steps) < .55*path
        if self.anchor is not None:
            delta = filtered-self.anchor
            error = np.linalg.norm(delta)
            # A short deliberate step can settle entirely inside the band.
            # Require a distinct tight cluster, not one outlying sample.
            if not moving and len(h) >= 4 and error > .15*radius and step < .2*error:
                recent = np.asarray([h[-j][1] for j in (1, 2, 3, 4)])
                shift = recent.mean(axis=0)-self.raw_center
                moving = np.vdot(shift, delta) > .5*error**2 and np.linalg.norm(recent-raw) < .3*error
            # Do not drop the full accumulated offset into IK on a marginal
            # departure. Small persistent drift moves the reference only by
            # its excess. A clear excursion or coherent motion releases it.
            if not moving and error < 2*radius:
                outside = error > radius
                if outside and self.outside:
                    gain = 2.*(error-radius)/error
                    if self.angular:
                        axis = cv2.Rodrigues(filtered @ self.anchor.T)[0]
                        self.anchor = cv2.Rodrigues(gain*axis)[0] @ self.anchor
                    else:
                        self.anchor = self.anchor+gain*delta
                    self.raw_center = self.raw_center+gain*(raw-self.raw_center)
                self.outside = outside
                return self.anchor
            self.reset()
        elif not moving and len(h) >= 4 and stamp-h[0][0] >= 225000:
            values = np.asarray([e[2].ravel() for e in h])
            deviation = np.linalg.norm(values-values.mean(axis=0), axis=1)
            if deviation.max() <= .55*self.radius and deviation[-1] <= .30*self.radius:
                self.anchor = filtered.copy()
                self.raw_center = np.mean([e[1] for e in h], axis=0)
        return filtered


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
