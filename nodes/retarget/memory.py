"""Causal, shoulder-relative upper arm and forearm motion in torso coordinates."""
from collections import deque

import numpy as np


def bones(body):
    wrist, elbow = body
    return np.stack((elbow, wrist-elbow))


def endpoints(segments):
    return np.stack((segments[0]+segments[1], segments[0]))


class MotionMemory:
    """Constant-velocity Kalman filters for the two 3-D bone vectors.

    Each segment has its own 2x2 position/velocity covariance shared by
    its three axes. Only accepted measurements advance the filter clock.
    """
    def __init__(self, horizon_ms=150):
        if not 0 <= horizon_ms <= 180:
            raise ValueError("prediction_ms must be between 0 and 180")
        self.horizon = horizon_ms * 1e-3
        self.window = deque(maxlen=9)
        self.stamp = 0
        self.velocity = np.zeros((2, 3))
        self.position = None

    def update(self, body, stamp, confidence):
        measured = bones(body)
        dt = (stamp-self.stamp)*1e-6
        if self.position is None or not 0 < dt < .2:
            self.window.clear()
            self.velocity.fill(0.)
            self.position = measured
            self.cov = np.tile(np.diag([.012**2, .6**2]), (2, 1, 1))
        else:
            f = np.array([[1., dt], [0., 1.]])
            g = np.array([dt*dt/2, dt])
            prior = f @ self.cov @ f.T + 8.**2*np.outer(g, g)
            variance = (.009/np.clip(confidence, .2, 1.))**2
            gain = prior[:, :, 0]/(prior[:, 0, 0]+variance)[:, None]
            estimate = self.position+dt*self.velocity
            innovation = measured-estimate
            self.position = estimate+gain[:, :1]*innovation
            self.velocity += gain[:, 1:]*innovation
            self.velocity /= np.maximum(1., np.linalg.norm(self.velocity, axis=1)[:, None]/1.5)
            self.cov = prior-gain[:, :, None]*prior[:, :1, :]
        self.stamp = stamp
        self.window.append(np.linalg.norm(measured, axis=1))

    def forecast(self, stamp, lengths=None):
        age = (stamp-self.stamp)*1e-6
        if self.position is None or not 0 < age < self.horizon:
            return None
        # Fade velocity to zero over the second part of a gap. Rotation of
        # a fixed-length segment is the tangential part of its velocity.
        coast = min(.08, self.horizon/2)
        t = age-max(0., age-coast)**2/(2*(self.horizon-coast))
        seg = self.position+t*self.velocity
        if lengths is not None:
            norm = np.linalg.norm(seg, axis=1)
            if min(norm) < .05:
                return None
            seg *= (lengths/norm)[:, None]
        return endpoints(seg)

    def uncertainty(self, stamp):
        age = max(0., (stamp-self.stamp)*1e-6)
        f = np.array([1., age])
        return np.sqrt(f @ self.cov @ f + (4*age**2)**2)
